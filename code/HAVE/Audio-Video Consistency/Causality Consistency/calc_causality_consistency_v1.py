# -*- coding: utf-8 -*-


import os
import re
import sys
import json
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import numpy as np


@dataclass
class AIHubConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 300


CAUSALITY_EVALUATION_PROMPT = """You are a video quality evaluation expert. Your task is to evaluate the CAUSALITY CONSISTENCY of a generated video.

## What is Causality Consistency?
Causality Consistency measures whether the causal relationships between events in the video are reasonable and consistent.

## What to Evaluate:
1. **Precondition-Result Matching**: Does each action trigger the corresponding effect?
   - Example: After turning on a light switch, the light should turn on
   - Example: Pouring water should cause the liquid level in the cup to rise

2. **Event Sequence Logic**: Do events happen in a logical order?
   - Cause should happen BEFORE effect
   - Actions should have visible consequences

3. **State Change Continuity**: Are state changes continuous and observable?
   - Look for VISIBLE CHANGES between before and after an action
   - Objects should not appear/disappear without explanation

## What NOT to Evaluate:
- Audio/material correctness (Plausibility) - whether sounds match materials
- Scale/intensity correctness (Scale) - whether sizes are accurate
- Visual quality, aesthetics, or realism

## Scoring Criteria (0-4 Scale):

**Score 0**: Event chain severely broken; results have no causes / causes have no results; impossible to understand.
- The event chain is severely broken
- Results have no causes / causes have no results
- Impossible to understand the narrative
- Example: Light is on before switch is pressed; objects appear/disappear without cause

**Score 1**: Multiple violations of basic causality or disordered sequence; key causal relationships frequently fail.
- Multiple violations of basic causality or disordered sequence
- Key causal relationships frequently fail
- Example: Multiple actions have no visible effects; effects happen before causes

**Score 2**: Main causal chain established, but with several jumps/instant state changes; sequence occasionally reversed.
- Main causal chain is established
- But has several jumps/instant state changes (no transition process)
- Sequence occasionally reversed
- Example: Water level jumps instantly without pouring process visible

**Score 3**: Causality generally reasonable; minor flaws that don't affect narrative understanding.
- Causality is generally reasonable
- Minor flaws that don't affect narrative understanding
- Example: Small timing issues; minor visual glitches in state changes

**Score 4**: Trigger-response clear and consistent; state changes have visible process; correct sequence throughout.
- Trigger-response is clear and consistent
- State changes have visible process/transitions
- Correct sequence throughout
- Example: Pouring water → liquid level rises gradually; pushing object → object moves and stops

## Positive Examples:
- Pouring water → liquid level in cup rises
- Pushing object → object moves and stops when obstructed
- Turning on switch → light illuminates
- Cutting bread → bread separates into pieces

## Negative Examples:
- Light is on BEFORE the switch is pressed
- Objects appear/disappear without narrative explanation
- Action happens but no visible effect (e.g., pouring but liquid level unchanged)
- Effect happens before cause

## Your Task:
Watch the video carefully and evaluate its causality consistency.

1. Check if the video shows the actions/events from the generation prompt
2. For each action, check if there's a visible EFFECT/RESULT
3. Check if the sequence is logical (cause before effect)
4. Look for state changes - compare BEFORE and AFTER each action
5. Note any violations of causality

## Output Format:
Output STRICT JSON ONLY (no markdown, no extra text):
{{
  "score": 0-4,
  "actions_found": ["action1", "action2", ...],
  "causal_pairs": [
    {{
      "action": "description of action",
      "effect": "description of effect (or 'none' if no visible effect)",
      "sequence_correct": true/false,
      "visible_change": true/false
    }},
  ],
  "violations": ["description of violation 1", "description of violation 2"],
  "reasoning": "brief explanation for the overall score"
}}
"""


def _safe_stem(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s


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


class CausalityEvaluator:

    def __init__(self, cfg: AIHubConfig):
        if not cfg.base_url:
            raise ValueError("AIHubConfig.base_url is empty")
        if not cfg.api_key:
            raise ValueError("AIHubConfig.api_key is empty")
        self.cfg = cfg

    def _encode_video(self, video_path: str) -> str:
        import base64

        with open(video_path, 'rb') as f:
            video_data = f.read()
        return base64.b64encode(video_data).decode()

    def evaluate_video(self, video_path: str) -> Dict[str, Any]:
        print(f"  Evaluating: {video_path}")

        video_base64 = self._encode_video(video_path)

        content = [
            {"type": "text", "text": CAUSALITY_EVALUATION_PROMPT},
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
                    url, headers, payload, self.cfg.timeout_sec, max_retries=1, api_name="VideoEvaluation"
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
                    time.sleep(wait_time)
                else:
                    return {"score": None, "error": str(last_error), "video_path": video_path}

        score = eval_result.get("score", 0)
        if not isinstance(score, int):
            try:
                score = int(score)
            except Exception:
                return {"score": None, "error": f"Invalid score value: {score}", "video_path": video_path}
        score = max(0, min(4, score))
        eval_result["score"] = score
        eval_result["video_path"] = video_path

        return eval_result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Causality Consistency Evaluation V2")

    _have_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--txt_dir", type=str,
                        default=str(_have_root / "Path" / "Video_Path" / "Causality Consistency"))
    parser.add_argument("--out_dir", type=str, default="Score_v1")

    parser.add_argument("--eval_rounds", type=int, default=3,
                        help="Number of repeated evaluations per video, averaging scores from multiple rounds")

    parser.add_argument("--llm_base_url", default=os.getenv("HAVE_LLM_BASE_URL", ""))
    parser.add_argument("--llm_api_key", default=os.getenv("HAVE_LLM_API_KEY", ""))
    parser.add_argument("--llm_model", default=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"))

    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = sorted(txt_dir.glob("*.txt"))
    txt_files = [f for f in txt_files if not f.name.startswith("score_")]
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_base_dir = SCRIPT_DIR / "Json"

    cfg = AIHubConfig(
        base_url=args.llm_base_url or os.getenv("HAVE_LLM_BASE_URL", ""),
        api_key=args.llm_api_key or os.getenv("HAVE_LLM_API_KEY", ""),
        model=args.llm_model,
        timeout_sec=300,
    )

    evaluator = CausalityEvaluator(cfg)
    print("Evaluator initialized.\n")

    for txt_file in txt_files:
        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [ln.strip() for ln in lines_in_txt if ln.strip()]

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
                print(f"\n【Processing】 {vp} (rounds={eval_rounds})")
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
                    lines.append(f"{stem},ERROR: {error_msg},{vp}")
                    print(f"  All {eval_rounds} round(s) failed: {error_msg}")

                json_data = {
                    "video_path": vp,
                    "eval_rounds": eval_rounds,
                    "successful_rounds": len(round_scores),
                    "final_score": final_score if round_scores else None,
                    "round_results": round_results,
                }
                json_path = json_dir / f"{stem}.json"
                json_path.write_text(
                    json.dumps(json_data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")

            except Exception as e:
                lines.append(f"{stem},ERROR: {str(e)},{vp}")
                print(f"  Error processing {vp}: {e}")

        lines.append("")
        if scores:
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.4f} (n={len(scores)})")
            lines.append(f"ALL_VIDEOS_MEDIAN_SCORE = {float(np.median(scores)):.4f}")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nSaved: {score_txt_path}\n")
