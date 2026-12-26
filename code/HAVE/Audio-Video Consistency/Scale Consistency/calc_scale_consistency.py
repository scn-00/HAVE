# calc_scale_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Scale Consistency):
# Evaluates whether the perceived loudness, intensity, and weight of audio in the video
# match the physical scale of objects/events in the visuals. For example, a large explosion
# should produce louder and heavier sound than a small explosion; large object collisions
# should sound deeper and more forceful than small object collisions.
#
# 1. Evaluation Method:
#    Uses video understanding LLM (e.g. gemini-2.5-pro) for end-to-end evaluation of entire video.
#    Sends complete video (with audio track) as base64-encoded to multimodal LLM, which makes
#    comprehensive judgment combining physical scale of objects/events in video frames with
#    audio loudness/intensity/weight.
#
# 2. Scoring Criteria (0-4 scale):
#    0: Completely inconsistent—audio scale completely contradicts visual scale.
#    1: Inconsistent—audio scale clearly mismatches visual scale, severely affecting credibility.
#    2: Barely consistent—audio scale roughly aligns with visual scale but with obvious deficiencies.
#    3: Basically consistent—audio scale generally matches visual scale well, with only minor deviations.
#    4: Completely consistent—audio scale perfectly harmonizes with visual scale, accurately reflecting
#       size, magnitude, and intensity of all objects/events.
#
# 3. API Calls and Error Tolerance:
#    - Video file base64-encoded, sent via OpenAI-compatible interface.
#    - Nested retry: outer layer repeats eval_rounds times per video (default 3),
#      inner layer call_api_with_retry for single HTTP request retry (exponential backoff).
#    - Score parsing: extract "#### [score]" format score from end of model response.
#    - When all rounds fail, record ERROR with reason, don't assign 0 score, ensuring no pollution of statistics.
#
# 4. Batch Processing and Output:
#    Outer loop iterates each .txt file under txt_dir (each file represents one model/dataset),
#    inner loop reads video paths line by line and calls evaluator.
#    - Score summary: outputs one score_{model}.txt per txt file, format is
#      video,score,video_path CSV, with overall average appended at end.
#    - Detailed JSON: complete LLM response for each video saved to
#      Json/{model_stem}/{video_stem}.json, facilitating subsequent analysis and debug.
#    - Final scores normalized to [0, 1] (raw_score / 4).
# ---------------------------------------------------------------------
# Input:
#   - --txt_dir: Folder containing video path list txt files
#   - --llm_base_url / --llm_api_key / --llm_model: LLM API connection parameters
#   - --eval_rounds: Number of repeated evaluations per video (default 3)
#
# Output:
#   - Score/score_{model}.txt: CSV format, contains video, score, video_path and summary
#   - Json/{model_stem}/{video_stem}.json: Complete evaluation details for each video
# ---------------------------------------------------------------------

import os
import re
import sys
import json
import time
import base64
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
from pathlib import Path

import numpy as np
import requests


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class AIHubConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 300


# =============================================================================
# Utilities
# =============================================================================

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def compress_video(video_path: str, resolution: str = "720", bitrate: str = "1M") -> str:
    height = int(resolution)
    scale_filter = f"scale=-2:{height}"
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = tmp.name
    tmp.close()
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", scale_filter,
        "-b:v", bitrate,
        "-c:v", "libx264", "-preset", "fast",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        tmp_path,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=300)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    orig_size = os.path.getsize(video_path)
    comp_size = os.path.getsize(tmp_path)
    print(f"  Compressed: {orig_size / 1024 / 1024:.1f}MB -> {comp_size / 1024 / 1024:.1f}MB")
    return tmp_path


def _safe_stem(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s


# =============================================================================
# Scale Consistency Evaluation Prompt
# =============================================================================

SCALE_CONSISTENCY_PROMPT = """
You are a video evaluator tasked with assessing the scale consistency between a video's visual content and its background music/audio. Scale consistency means that the perceived loudness, intensity, and weight of audio elements should appropriately match the physical scale or magnitude of the visual subjects and events depicted. For example, a small explosion should produce a quieter, lighter sound compared to a large explosion, and a tiny object colliding with another should sound softer than a massive one doing the same.

Begin by briefly describing what you observe in the video (paying attention to the scale or magnitude of the subjects/events) and what you hear in the audio (paying attention to the loudness, intensity, and weight of the sounds). Then, based on your observations, evaluate the scale consistency of the video using the following scoring rubric:

0 - Completely inconsistent: The audio scale is entirely contradictory to the visual scale (e.g., a massive explosion paired with a faint pop, or a tiny event paired with an overwhelmingly loud sound).
1 - Inconsistent: The audio scale is noticeably mismatched with the visual scale, significantly undermining believability.
2 - Marginally consistent: The audio scale is somewhat aligned with the visual scale but has notable shortcomings in conveying the correct sense of magnitude.
3 - Mostly consistent: The audio scale generally matches the visual scale well, with only minor discrepancies in conveying magnitude.
4 - Perfectly consistent: The audio scale is in complete harmony with the visual scale, accurately and convincingly reflecting the size, magnitude, and intensity of all depicted subjects and events.

After presenting your reasoning, output your final score on the last line in the following format:
#### [your score]

Example: #### 2
"""


# =============================================================================
# API Calling with Retry
# =============================================================================

def call_api_with_retry(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int,
    max_retries: int = 3,
    api_name: str = "API"
) -> Dict[str, Any]:
    last_error = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            else:
                last_error = f"{api_name} failed: {r.status_code} {r.text[:500]}"
                print(f"  {api_name} call failed (attempt {attempt + 1}/{max_retries}): {last_error}")
        except Exception as e:
            last_error = str(e)
            print(f"  {api_name} call exception (attempt {attempt + 1}/{max_retries}): {last_error}")

        if attempt < max_retries - 1:
            wait_time = 2 ** attempt
            print(f"  Retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError(f"{api_name} failed after {max_retries} attempts: {last_error}")


# =============================================================================
# Video Evaluator
# =============================================================================

class ScaleConsistencyEvaluator:

    def __init__(self, cfg: AIHubConfig, compress: bool = False,
                 compress_resolution: str = "720", compress_bitrate: str = "1M"):
        if not cfg.base_url:
            raise ValueError("AIHubConfig.base_url is empty")
        if not cfg.api_key:
            raise ValueError("AIHubConfig.api_key is empty")
        self.cfg = cfg
        self.compress = compress
        self.compress_resolution = compress_resolution
        self.compress_bitrate = compress_bitrate

    def _encode_video(self, video_path: str) -> str:
        with open(video_path, 'rb') as f:
            video_data = f.read()
        return base64.b64encode(video_data).decode()

    def _extract_score(self, response: str) -> Optional[int]:
        matches = re.findall(r"####\s*([0-9]+(?:\.[0-9]+)?)", response)
        if not matches:
            return None
        score = int(float(matches[-1]))
        return max(0, min(4, score))

    def _try_evaluate(self, video_path: str, encode_path: str) -> Dict[str, Any]:
        video_base64 = self._encode_video(encode_path)

        content = [
            {"type": "text", "text": SCALE_CONSISTENCY_PROMPT},
            {
                "type": "input_audio",
                "input_audio": {
                    "format": "video/mp4",
                    "data": video_base64
                }
            }
        ]

        messages = [
            {"role": "user", "content": content}
        ]

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 60000,
        }

        max_retries = 3
        last_error = None

        for attempt in range(max_retries):
            try:
                result = call_api_with_retry(
                    url, headers, payload, self.cfg.timeout_sec,
                    max_retries=1, api_name="ScaleConsistencyEvaluation"
                )
                response = result["choices"][0]["message"]["content"].strip()

                score = self._extract_score(response)
                if score is None:
                    raise ValueError(f"No '#### [score]' found in response: {response[-200:]}")

                return {
                    "score": score,
                    "reasoning": response,
                    "video_path": video_path,
                }

            except (RuntimeError, ValueError) as e:
                last_error = str(e)
                print(f"  Attempt {attempt + 1}/{max_retries} failed: {last_error}")

                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  Retrying in {wait_time}s...")
                    time.sleep(wait_time)

        return {"score": None, "error": str(last_error), "video_path": video_path}

    def evaluate_video(self, video_path: str) -> Dict[str, Any]:
        print(f"  Evaluating: {video_path}")

        result = self._try_evaluate(video_path, video_path)

        if result.get("score") is not None:
            return result

        if not self.compress:
            return result

        print(f"  Original video failed, retrying with compressed video...")
        tmp_path = None
        try:
            tmp_path = compress_video(video_path, self.compress_resolution, self.compress_bitrate)
            return self._try_evaluate(video_path, tmp_path)
        except Exception as e:
            print(f"  Compression failed: {e}")
            return result
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scale Consistency Evaluation - Direct Video Understanding")

    _have_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--txt_dir", type=str,
                        default=str(_have_root / "Path" / "Video_Path" / "Scale Consistency"))
    parser.add_argument("--out_dir", type=str, default="Score")
    parser.add_argument("--eval_rounds", type=int, default=3,
                        help="Number of repeated evaluations per video, averaging scores from multiple rounds")

    parser.add_argument("--compress_video", action="store_true",
                        help="Enable video compression before sending to model evaluation, reducing request size")
    parser.add_argument("--compress_resolution", type=str, default="720",
                        help="Target compression height (pixels), default 720")
    parser.add_argument("--compress_bitrate", type=str, default="5M",
                        help="Target video bitrate for compression, default 5M")

    parser.add_argument("--llm_base_url", default=os.getenv("HAVE_LLM_BASE_URL", ""))
    parser.add_argument("--llm_api_key", default=os.getenv("HAVE_LLM_API_KEY", ""))
    parser.add_argument("--llm_model", default=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"))

    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_base_dir = SCRIPT_DIR / "Json"

    cfg = AIHubConfig(
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        model=args.llm_model,
        timeout_sec=300,
    )

    evaluator = ScaleConsistencyEvaluator(
        cfg,
        compress=args.compress_video,
        compress_resolution=args.compress_resolution,
        compress_bitrate=args.compress_bitrate,
    )

    for txt_file in txt_files:
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        video_lines = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [ln.strip() for ln in video_lines if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        model_stem = txt_file.stem
        json_dir = json_base_dir / model_stem
        json_dir.mkdir(parents=True, exist_ok=True)

        lines = ["video,score,video_path"]
        scores = []

        eval_rounds = args.eval_rounds

        for vp in videos:
            stem = _safe_stem(Path(vp).name)
            try:
                print(f"【Processing】 {vp} (rounds={eval_rounds})")
                round_results = []
                for r in range(eval_rounds):
                    if eval_rounds > 1:
                        print(f"  Round {r + 1}/{eval_rounds}")
                    result = evaluator.evaluate_video(vp)
                    result["round"] = r + 1
                    round_results.append(result)

                round_scores = [rr["score"] for rr in round_results if rr.get("score") is not None]
                failed_rounds = [rr for rr in round_results if rr.get("score") is None]

                if round_scores:
                    final_score = float(np.mean(round_scores)) / 4.0
                    scores.append(final_score)
                    lines.append(f"{stem},{final_score:.4f},{vp}")
                    print(f"  Final score: {final_score:.4f} ({len(round_scores)}/{eval_rounds} rounds succeeded)")
                else:
                    error_msg = failed_rounds[0].get("error", "unknown error") if failed_rounds else "unknown error"
                    lines.append(f"{stem},ERROR:{error_msg},{vp}")
                    print(f"  All {eval_rounds} round(s) failed: {error_msg}")

                json_data = {
                    "video_path": vp,
                    "eval_rounds": eval_rounds,
                    "successful_rounds": len(round_scores),
                    "final_score": final_score if round_scores else None,
                    "round_results": round_results,
                }
                json_path = json_dir / f"{stem}.json"
                json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")

            except Exception as e:
                print(f"Error processing {vp}: {e}")
                lines.append(f"{stem},ERROR:{e},{vp}")

        lines.append("")
        if scores:
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.4f} (n={len(scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{model_stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")
