# calc_scene_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Scene Consistency):
# Evaluates whether audio-suggested scene matches visual scene in video.
#
# 1. Evaluation Method:
#    Directly uses video understanding LLM (e.g. gemini-2.5-pro) for end-to-end evaluation of entire video.
#    Sends complete video (with audio track) as base64-encoded to multimodal LLM, which judges
#    whether audio-suggested scene matches visual scene.
#
# 2. Evaluation Content:
#    - Whether audio type matches visual scene (e.g. ocean waves with beach visuals)
#    - Whether audio emotion/atmosphere harmonizes with visual content (e.g. cheerful music with active scenes)
#    - Whether narration/dialogue content corresponds to visuals (e.g. whether described content appears in frames)
#
# 3. Scoring Criteria (0-4 scale):
#    0: Audio-suggested scene completely different category from visual scene (e.g. indoor vs outdoor)
#    1: Audio is pure background music, cannot suggest specific scene
#    2: Scene category matches, but key attributes (time/weather/atmosphere) conflict
#    3: Scenes basically consistent, only minor deviations
#    4: Audio-suggested scene highly consistent with visual scene
#
# 4. API Calls and Error Tolerance:
#    - Video file read then base64-encoded, sent via OpenAI-compatible interface.
#    - Nested retry: outer layer retries entire "API call + score parsing" flow (max 3 times),
#      inner layer call_api_with_retry for single HTTP request retry.
#    - When all retries fail, return {"score": None, "error": "..."} instead of 0 score.
#
# 5. Batch Processing and Output:
#    Outer loop iterates each .txt file under txt_dir (each file represents one model/dataset),
#    inner loop reads video paths line by line and calls evaluator.
#    - Each video evaluated eval_rounds times (default 3), take average of successful rounds and normalize to 0-1.
#    - Score summary: outputs one score_{model}.txt per txt file.
#    - Detailed JSON: complete evaluation details for each video saved to Json/{model_stem}/{video_stem}.json.
# ---------------------------------------------------------------------
# Input:
#   - --txt_dir: Folder containing video path list txt files
#   - --llm_base_url / --llm_api_key / --llm_model: LLM API connection parameters
#
# Output:
#   - Score/score_{model}.txt: CSV format, contains video, score, video_path and summary statistics
#   - Json/{model_stem}/{video_stem}.json: Complete evaluation details for each video
#
# Environment dependencies:
#   - pip install requests numpy
# ---------------------------------------------------------------------

import os
import re
import sys
import json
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
    """LLM API configuration"""
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 300


# =============================================================================
# Utilities
# =============================================================================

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
# Evaluation Prompt
# =============================================================================

SCENE_CONSISTENCY_PROMPT = """You are evaluating whether the SCENE implied by the audio matches the SCENE shown in the video visuals.

Focus on: location type (indoor/outdoor, kitchen/street/beach/office etc.), time of day and lighting (daytime/night/sunset etc.), and environmental elements (weather, ambient sounds matching the location).

DO NOT evaluate: whether character actions match the audio; whether on-screen text matches the audio.

--- HOW TO INTERPRET THE AUDIO ---

Step 1: Determine whether the audio implies a specific scene.
  - Narration/dialogue → listen carefully to ALL scene-related details mentioned in the words:
      Extract: location names, place descriptions, environmental references, time of day mentions,
               AND specific objects or items that are characteristic of a particular scene
      Example: "The city never sleeps" → implies urban city scene
      Example: "Signal ride" + "yellow cab" → implies outdoor city street (yellow cab should be visible)
      Example: "The runner crosses the finish line" → implies outdoor sports venue / track
      Example: "She placed the coffee cup on the desk" → implies indoor office or home setting; desk and cup should be present
      Example: "The waves crashed against the rocks" → implies seaside outdoor; rocks and waves should be visible
      Pay attention to ANY word that implies:
        - WHERE the scene takes place (location, venue, environment)
        - WHAT TIME it is (morning, night, sunset, rush hour)
        - WHAT OBJECTS should be present in the scene (furniture, vehicles, natural elements, props)
      When narration mentions specific objects (e.g. a taxi, a desk, a bonfire, a swimming pool),
      check whether those objects are actually visible in the video — their presence or absence affects the score
  - Environmental sounds → infer the scene from the sound type:
      rain sounds → rainy outdoor scene
      ocean waves + seagulls → seaside outdoor
      crowd cheering → public venue / stadium
      keyboard + air conditioning hum → indoor office
      birds chirping + wind → outdoor nature
  - Pure background music (no environmental sounds, no narration) → audio implies NO specific scene → assign score 1 immediately, do not continue

--- SCORING CRITERIA ---

0 = Audio implies a specific scene, but the scene CATEGORY is completely different from the visual scene
  - The location type is fundamentally different (indoor vs outdoor, nature vs city, private vs public)
  - Example: Ocean waves + seagulls (implies seaside outdoor) → video shows indoor kitchen
  - Example: Narration says "in the forest" → video shows city street
  - Example: Office keyboard + AC hum (implies indoor office) → video shows outdoor camping

1 = Audio is pure background music with no environmental sounds or narration
  - Audio cannot imply any specific scene, so no conflict can be determined
  - Default score: not a match, but not a mismatch either
  - Example: Upbeat pop music + any visual scene → score 1
  - Example: Epic orchestral music + any visual scene → score 1

2 = Audio implies a scene, scene CATEGORY matches, but key attributes conflict
  - The broad location type is the same, but time of day, weather, or atmosphere clearly differ
  - Example: Rain sounds + car splashing (implies rainy night street) → video shows sunny daytime street (both street, but weather and time conflict)
  - Example: Narration says "quiet evening park" → video shows bright midday park (both park, but time conflicts)
  - Example: Loud market crowd sounds (implies busy market) → video shows quiet empty supermarket (both shopping, but atmosphere conflicts)

3 = Audio-implied scene and visual scene are basically consistent, with only minor deviations
  - Scene category and main attributes mostly match; small details differ but do not affect overall understanding
  - Example: Audio implies nighttime city street → video shows dusk city street (close but not exact)
  - Example: Narration says "in the forest" → video shows a city park (both natural green spaces, but not identical)
  - Example: Ocean wave sounds → video shows a lakeside scene (both outdoor waterside, but sea vs lake)

4 = Audio-implied scene and visual scene are highly consistent
  - Location type, time/lighting, and environmental elements all align well
  - Example: Rain sounds + car splashing (implies rainy night street) → video shows wet pavement reflections, streetlights, nighttime
  - Example: Narration says "at the beach at sunset" → video shows a sunset seaside scene
  - Example: Stadium crowd cheering → video shows sports arena with audience

--- DECISION FLOW ---

1. Can the audio imply a specific scene? (narration or environmental sounds present?)
   → NO (pure background music) → SCORE 1, stop here

2. Is the scene CATEGORY (indoor/outdoor, nature/city, etc.) the same?
   → NO (completely different category) → SCORE 0

3. Is the scene category the same but key attributes (time/weather/atmosphere) conflict?
   → YES (multiple conflicts) → SCORE 2
   → Minor deviations only → SCORE 3
   → Highly consistent → SCORE 4

Output your response in the following format:
AUDIO_SCENE: <what scene does the audio imply, or "pure background music — no scene implied">
VISUAL_SCENE: <location type, time of day, lighting, environmental elements shown>
REASONING: <state whether audio implies a scene; if yes, compare scene category and key attributes; explain your score>
SCORE: <a single integer from 0 to 4>"""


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
    import time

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
# Score Extraction
# =============================================================================

def extract_score_from_response(response_text: str) -> Optional[float]:
    text = response_text.strip()

    score_line_match = re.search(r'SCORE\s*[:：]\s*([0-4])', text, re.IGNORECASE)
    if score_line_match:
        return float(score_line_match.group(1))

    matches = re.findall(r'\b([0-4])\b', text)
    if matches:
        return float(matches[-1])

    numbers = re.findall(r'\d+', text)
    if numbers:
        return float(max(0, min(4, int(numbers[-1]))))

    return None


# =============================================================================
# Video Evaluator
# =============================================================================

class SceneConsistencyEvaluator:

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

    def _try_evaluate(self, video_path: str, encode_path: str) -> Dict[str, Any]:
        import time

        video_base64 = self._encode_video(encode_path)

        content = [
            {"type": "text", "text": SCENE_CONSISTENCY_PROMPT},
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
                    url, headers, payload, self.cfg.timeout_sec, max_retries=1, api_name="SceneConsistencyEvaluation"
                )
                response = result["choices"][0]["message"]["content"].strip()

                raw_score = extract_score_from_response(response)

                if raw_score is None:
                    raise ValueError(f"Failed to extract score from response: {response[:200]}...")

                score = int(raw_score)
                score = max(0, min(4, score))

                return {
                    "score": score,
                    "video_path": video_path,
                    "model_response": response,
                    "error": None,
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

    parser = argparse.ArgumentParser(description="Scene Consistency Evaluation - Direct Video Understanding")

    _have_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--txt_dir", type=str,
                        default=str(_have_root / "Path" / "Video_Path" / "Scene Consistency"))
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

    evaluator = SceneConsistencyEvaluator(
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
