# calc_acoustic_fullness.py
# ---------------------------------------------------------------------
# Core Processing Logic (Acoustic Fullness / Frequency Richness):
# Evaluate the spectral richness and frequency band energy distribution balance of video audio,
# determining whether there are frequency gaps, breaks, or any frequency band that is
# abnormally strong/weak.
#
# 1. Evaluation Method:
#    Directly use video understanding large model (e.g., gemini-2.5-pro) for end-to-end
#    evaluation of entire video. Does not extract audio features, does not rely on traditional
#    audio quality models like NISQA, but instead encodes complete video (with audio track)
#    in base64 and sends to multimodal LLM, which makes comprehensive judgment on audio
#    frequency fullness by combining video scene context.
#
# 2. Scene-Appropriate Evaluation:
#    Frequency fullness evaluation criteria dynamically adjust based on video scene type:
#    - Quiet dialogue/interview: Mid-frequency (250Hz-4kHz speech range) dominant is acceptable,
#      no penalty for lacking low frequency.
#    - Natural/outdoor scenes: Expect wider spectrum (wind, birds, water add high frequency).
#    - Music performance/concert: Require full frequency coverage (low freq instruments, vocals, cymbal high freq).
#    - Action/explosion scenes: Expect strong low-frequency impact.
#    - Environmental sound/background music: Expect balance, no single frequency band should dominate.
#    Model first identifies scene type, then judges whether frequency characteristics are "scene-appropriate",
#    avoiding unfair penalties for simple scenes.
#
# 3. Scoring Criteria (0-4 scale):
#    0: Severe frequency loss/gaps (strong telephone effect) or frequency bands abnormally exploding, unusable.
#    1: Obviously unbalanced—low frequency missing/booming, high frequency missing/harsh, clearly "thin/muffled/explosive" affecting experience.
#    2: Acceptable but slightly thin or muffled; some sections have abnormally prominent/missing frequency bands.
#    3: Generally balanced; minor sections slightly bright/dark but doesn't affect main experience.
#    4: Complete frequency band coverage, natural energy distribution; proper low-frequency support and high-frequency detail.
#
# 4. API Call and Error Tolerance:
#    - Video file is read and base64 encoded, sent through OpenAI-compatible interface
#      (base_url + /chat/completions).
#    - Dual-layer retry: outer layer retries entire "API call + JSON parsing" flow (max 3 times),
#      inner call_api_with_retry targets single HTTP request retry (exponential backoff 1s/2s/4s).
#    - JSON parsing fallback: first try direct json.loads, if fails then strip markdown fences and retry,
#      finally use regex to extract first {...} object.
#    - When all retries fail, return {"score": 0, "error": "..."} instead of throwing exception,
#      ensuring batch process doesn't stop due to single video failure.
#
# 5. Batch Processing and Output:
#    Outer loop iterates through each .txt file in txt_dir (each file represents a model/dataset),
#    inner loop reads video paths line by line and calls evaluator.
#    - Score summary: Each txt file outputs score_{model}.txt in CSV format
#      video,score,video_path, with overall average and median at the end.
#    - Detailed JSON: Each video's complete LLM return (including score, scene_type,
#      frequency_bands, issues, positive_aspects, reasoning, etc.) saved to
#      Json/{model_stem}/{video_stem}.json for later analysis and debugging.
# ---------------------------------------------------------------------
# Code Description:
#
# Input:
#   - --txt_dir: Folder containing video path list txt files
#     (default Path/Video_Path/Acoustic Fullness/, one video absolute path per line per txt)
#   - --llm_base_url / --llm_api_key / --llm_model: LLM API connection parameters
#
# Processing Flow:
#   Create Evaluator (once) -> Iterate txt files -> Per-video base64 encode + LLM evaluation
#   -> Parse JSON result -> Save per-video JSON + summary score txt
#
# Output:
#   - Score/score_{model}.txt: CSV format with video, score, video_path and summary statistics
#   - Json/{model_stem}/{video_stem}.json: Each video's complete evaluation details
#
# Dependencies:
#   - pip install requests numpy
#   - Need accessible video understanding model API (e.g., gemini-2.5-pro)
#
# Notes:
#   - Evaluator created only once in main, all videos share same instance, avoid repeated initialization.
#   - Score values are integers 0-4, clamped before writing; summary statistics marked with /4.
#   - This script does not involve local pretrained_models, pure API calls.
# ---------------------------------------------------------------------

import os
import re
import sys
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import numpy as np

# =============================================================================
# Configuration
# =============================================================================

@dataclass
class AIHubConfig:
    """LLM API Configuration"""
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 300


# =============================================================================
# Utilities
# =============================================================================

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def _safe_stem(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s


# =============================================================================
# Frequency Fullness Evaluation Prompt
# =============================================================================

FREQUENCY_FULLNESS_PROMPT = """You are an audio quality evaluation expert. Your task is to evaluate the FREQUENCY FULLNESS of the audio in this video.

## What is Frequency Fullness?
Frequency Fullness measures the spectral richness and balance of audio - whether high and low frequencies are missing or excessive, **IN THE CONTEXT OF THE VIDEO'S ACTUAL SCENE**.

## CRITICAL: Scene-Appropriate Evaluation
**The frequency spectrum should match what the video scene naturally requires.** Do NOT penalize audio for having a "simple" spectrum if the scene is simple.

### Scene Types and Expected Frequency Characteristics:

**1. Quiet Dialogue/Interview Scene:**
- Expected: Primarily mid frequencies (speech range 250Hz-4kHz)
- Acceptable: Limited low/high frequencies (no music, no ambient sounds)
- NOT a problem: "Thin" sound is OK for a quiet room conversation
- Problem: Should still have natural speech formants, not telephone-quality

**2. Nature/Outdoor Scene:**
- Expected: Broader spectrum (wind, birds, water sounds add high freq)
- Acceptable: Some low-frequency presence from environment
- Problem: Missing environmental audio richness

**3. Music Performance/Concert:**
- Expected: Full spectrum (bass instruments, vocals, cymbals)
- Problem: Missing bass or treble would be noticeable

**4. Action/Explosion Scene:**
- Expected: Strong low frequencies (impact sounds)
- Acceptable: Temporarily imbalanced during intense moments
- Problem: Thin explosions, weak impacts

**5. Ambient/Background Music:**
- Expected: Balanced, supporting the mood
- Problem: Any frequency band dominating or missing unnaturally

## What to Evaluate:
1. **Scene Context First**: What type of scene is this? What sounds SHOULD be present?
2. **Frequency Band Appropriateness**: Are the frequency bands appropriate for the scene?
   - Low frequency (bass): 20Hz - 250Hz - warmth, impacts, bass instruments
   - Mid frequency: 250Hz - 4kHz - speech core, most instruments
   - High frequency (treble): 4kHz - 20kHz - clarity, air, details, effects

3. **Energy Distribution Balance**: Is the energy distribution natural for the scene?
   - A dialogue scene naturally has less bass - this is NOT a flaw
   - A concert scene should have full bass - missing bass IS a flaw

## What NOT to Evaluate:
- Noise artifacts (Purity) - background noise, clicks, pops
- Naturalness - whether it sounds like a real recording
- Volume level or dynamic range
- DO NOT penalize simple scenes for having simple audio

## Scoring Criteria (0-4 Scale):

**Score 0**: Severe frequency loss/gaps (strong telephone effect) or frequency bands abnormally exploding, unusable.
- Severe frequency loss or gaps
- Strong "telephone effect" (only mid frequencies)
- Frequency bands abnormally exploding
- Completely unusable audio
- Example: Sounds like a bad phone call; harsh high-frequency noise throughout

**Score 1**: Obviously unbalanced: low frequency missing/booming, high frequency missing/harsh, clearly "thin/muffled/explosive" affecting experience.
- Obviously unbalanced frequency distribution
- Low frequency missing (thin sound) or excessive (booming)
- High frequency missing (muffled) or excessive (harsh/piercing)
- Clearly affects listening experience
- Example: All bass missing, sounds tinny; or bass so heavy it drowns everything

**Score 2**: Acceptable but slightly thin or muffled; some sections have abnormally prominent/missing frequency bands.
- Acceptable overall but skewed
- Slightly thin (lacking low end) or muffled (lacking high end)
- Some sections have frequency anomalies
- Example: Speech is clear but music lacks bass; some parts sound boxy

**Score 3**: Generally balanced; minor sections slightly bright or dark but doesn't affect main experience.
- Generally balanced frequency distribution
- Minor sections slightly bright (too much high freq) or dark (too much low freq)
- Doesn't significantly affect listening experience
- Example: Mostly good balance with occasional slight harshness in highs

**Score 4**: Complete frequency band coverage, natural energy distribution; proper low-frequency support and high-frequency detail.
- Complete frequency band coverage
- Natural energy distribution across bands
- Proper low-frequency support (warmth without booming)
- High-frequency details present but not harsh
- Example: Voice has both warmth and clarity; music has bass support without overwhelming, high details without piercing

## Positive Examples:
- Human voice has both warmth (low-mid) and clarity (high-mid)
- Music has bass support without booming, rich high-frequency details without harshness
- Full, natural sound with no obvious gaps in frequency spectrum

## Negative Examples:
- Sounds like telephone throughout (low frequencies missing)
- Low-frequency booming covers all details (muddy sound)
- High-frequency piercing causes ear fatigue or excessive hissing
- Obvious frequency gaps or holes in the spectrum

## Evaluation Process:
1. **Identify the scene type** - What is happening in the video?
2. **Determine expected frequency characteristics** - What SHOULD this scene sound like?
3. **Evaluate actual frequency balance** - How does it compare to expectations?
4. **Score based on appropriateness** - Not on "richness" alone

## Output Format:
Output STRICT JSON ONLY (no markdown, no extra text):
{{
  "score": 0-4,
  "scene_type": "dialogue/music/action/nature/ambient/other",
  "expected_spectrum": "brief description of what frequency spectrum this scene should have",
  "frequency_bands": {{
    "low_freq": "present/missing/excessive/appropriate_for_scene",
    "mid_freq": "present/missing/excessive/appropriate_for_scene",
    "high_freq": "present/missing/excessive/appropriate_for_scene"
  }},
  "issues": ["issue1", "issue2", ...],
  "positive_aspects": ["aspect1", "aspect2", ...],
  "overall_character": "thin/warm/balanced/muffled/bright/harsh/scene-appropriate/etc",
  "reasoning": "explain why this score is appropriate for THIS scene type"
}}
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
    """Generic API call method with retry mechanism"""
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
# Video Evaluator
# =============================================================================

class FrequencyFullnessEvaluator:
    """Use video understanding model to directly evaluate audio frequency fullness"""

    def __init__(self, cfg: AIHubConfig):
        if not cfg.base_url:
            raise ValueError("AIHubConfig.base_url is empty")
        if not cfg.api_key:
            raise ValueError("AIHubConfig.api_key is empty")
        self.cfg = cfg

    def _encode_video(self, video_path: str) -> str:
        """Encode video file to base64"""
        import base64

        with open(video_path, 'rb') as f:
            video_data = f.read()
        return base64.b64encode(video_data).decode()

    def evaluate_video(self, video_path: str) -> Dict[str, Any]:
        """
        Evaluate audio frequency fullness of a single video

        Args:
            video_path: Video file path

        Returns:
            Dictionary containing score, frequency_bands, issues, positive_aspects, reasoning, etc.
        """
        print(f"  Evaluating: {video_path}")

        video_base64 = self._encode_video(video_path)

        content = [
            {"type": "text", "text": FREQUENCY_FULLNESS_PROMPT},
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
                    url, headers, payload, self.cfg.timeout_sec, max_retries=1, api_name="FrequencyFullnessEvaluation"
                )
                response = result["choices"][0]["message"]["content"].strip()

                response_cleaned = re.sub(r"^```(json)?", "", response).strip()
                response_cleaned = re.sub(r"```$", "", response_cleaned).strip()

                try:
                    eval_result = json.loads(response_cleaned)
                except json.JSONDecodeError:
                    match = re.search(r'\{.*\}', response_cleaned, re.DOTALL)
                    if match:
                        try:
                            eval_result = json.loads(match.group(0))
                        except json.JSONDecodeError as e:
                            raise ValueError(f"Failed to parse JSON from response: {e}")
                    else:
                        raise ValueError(f"No JSON object found in response: {response[:200]}...")

                if "score" not in eval_result:
                    raise ValueError(f"Missing 'score' field in response: {eval_result}")

                break

            except (RuntimeError, ValueError, json.JSONDecodeError) as e:
                last_error = str(e)
                print(f"  Attempt {attempt + 1}/{max_retries} failed: {last_error}")

                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  Retrying in {wait_time}s...")
                    import time
                    time.sleep(wait_time)
                else:
                    return {"score": None, "error": str(last_error), "video_path": video_path}

        score = eval_result.get("score", 0)
        if not isinstance(score, int):
            try:
                score = int(score)
            except:
                score = 0
        score = max(0, min(4, score))
        eval_result["score"] = score
        eval_result["video_path"] = video_path

        return eval_result


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Frequency Fullness Evaluation V2 - Direct Video Understanding")

    _have_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--txt_dir", type=str,
                        default=str(_have_root / "Path" / "Video_Path" / "Acoustic Fullness"))
    parser.add_argument("--out_dir", type=str, default="Score")
    parser.add_argument("--eval_rounds", type=int, default=3,
                        help="Number of evaluation rounds per video, take average of multiple scores")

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

    evaluator = FrequencyFullnessEvaluator(cfg)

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
