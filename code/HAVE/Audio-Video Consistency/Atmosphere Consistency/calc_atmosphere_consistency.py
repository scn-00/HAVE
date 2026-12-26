import os
import re
import sys
import json
import time
import base64
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from pathlib import Path

import numpy as np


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
# Prompt (unchanged from paper)
# =============================================================================

PROMPT = """
You are a video evaluator tasked with assessing the atmospheric consistency between a video's visual content and its background music/audio (e.g., a video with a somber tone should not feature upbeat or cheerful audio elements).

Begin by briefly describing what you observe in the video and what you hear in the audio. Then, based on your observations, evaluate the atmospheric consistency of the video using the following scoring rubric:

0 - Completely inconsistent: The visual and audio atmospheres are entirely contradictory or nonsensical in combination.
1 - Inconsistent: The visual and audio atmospheres are noticeably mismatched.
2 - Marginally consistent: The visual and audio atmospheres are somewhat aligned but have notable shortcomings.
3 - Mostly consistent: The visual and audio atmospheres are generally well-matched.
4 - Perfectly consistent: The visual and audio atmospheres are in complete harmony and complement each other excellently.

After presenting your reasoning, output your final score on the last line in the following format:
#### [your score]

Example: #### 2
"""


# =============================================================================
# Utilities
# =============================================================================

def _safe_stem(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s


def encode_video_base64(video_path: str) -> str:
    with open(video_path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


def compress_video(video_path: str, resolution: str = "720", bitrate: str = "5M") -> str:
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


def extract_score_from_text(text: str) -> Optional[int]:
    matches = re.findall(r"####\s*([0-9]+(?:\.[0-9]+)?)", text)
    if not matches:
        return None
    score = int(float(matches[-1]))
    return max(0, min(4, score))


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
    import requests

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
# Evaluator
# =============================================================================

class AtmosphereConsistencyEvaluator:

    def __init__(self, cfg: AIHubConfig, compress: bool = False,
                 compress_resolution: str = "720", compress_bitrate: str = "5M"):
        if not cfg.base_url:
            raise ValueError("AIHubConfig.base_url is empty")
        if not cfg.api_key:
            raise ValueError("AIHubConfig.api_key is empty")
        self.cfg = cfg
        self.compress = compress
        self.compress_resolution = compress_resolution
        self.compress_bitrate = compress_bitrate

    def _try_evaluate(self, video_path: str, encode_path: str) -> Dict[str, Any]:
        video_base64 = encode_video_base64(encode_path)

        content = [
            {"type": "text", "text": PROMPT},
            {
                "type": "input_audio",
                "input_audio": {
                    "format": "video/mp4",
                    "data": video_base64
                }
            }
        ]

        messages = [{"role": "user", "content": content}]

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
                    max_retries=1, api_name="AtmosphereConsistencyEvaluation"
                )
                response_text = result["choices"][0]["message"]["content"].strip()
                score = extract_score_from_text(response_text)

                if score is None:
                    raise ValueError(f"Failed to parse score from response: {response_text[:200]}...")

                return {
                    "score": score,
                    "response": response_text,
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
            compressed_result = self._try_evaluate(video_path, tmp_path)
            compressed_result["compressed"] = True
            return compressed_result
        except Exception as e:
            print(f"  Compression/retry failed: {e}")
            return result
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Atmosphere Consistency Evaluation")

    _have_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--txt_dir", type=str,
                        default=str(_have_root / "Path" / "Video_Path" / "Atmosphere Consistency"))
    parser.add_argument("--out_dir", type=str, default="Score")
    parser.add_argument("--eval_rounds", type=int, default=3,
                        help="Number of independent evaluations per video, averaging scores")

    parser.add_argument("--compress_video", action="store_true",
                        help="Retry with compressed video if API call fails")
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

    evaluator = AtmosphereConsistencyEvaluator(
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
