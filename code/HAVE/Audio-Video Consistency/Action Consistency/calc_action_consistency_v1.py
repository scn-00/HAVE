

prompt = (
    "You are a professional video quality evaluator. Watch this video and assess "
    "whether the subject's actions match the actions described in the audio "
    "narration/voiceover.\n"
    "\n"
    "Key aspects:\n"
    "- Whether action types match the audio description\n"
    "- Whether action timing and duration match\n"
    "- Whether action targets, directions, and counts match the description\n"
    "\n"
    "Scoring criteria (0–4):\n"
    "- 0: Audio describes actions but the visuals show nothing corresponding or "
    "relevant; cannot judge.\n"
    "- 1: Action types clearly wrong or timing severely mismatched, impairing "
    "comprehension.\n"
    "- 2: Main actions correct, but details often wrong (target, direction, count, "
    "duration).\n"
    "- 3: Action types/targets/timing mostly consistent; minor deviations don't "
    "affect understanding.\n"
    "- 4: Start/end points, counts, intensity, and rhythm highly consistent with "
    "the description.\n"
    "\n"
    "Note: Do not evaluate audio alignment timing or causal plausibility."
)


PROMPT_TEMPLATE = """$DESC
After presenting your reasoning, output your final score on the last line in the following format:
#### [your score]

Example: #### 2
"""


import argparse
import base64
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class APIConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 300


def _safe_stem(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s


def video_to_base64(video_path: str) -> str:
    with open(video_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_api_with_retry(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int,
    max_retries: int = 3,
) -> Dict[str, Any]:
    import requests

    last_error = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            else:
                last_error = f"HTTP {r.status_code}: {r.text[:500]}"
                print(f"  API call failed (attempt {attempt + 1}/{max_retries}): {last_error}")
        except Exception as e:
            last_error = str(e)
            print(f"  API call exception (attempt {attempt + 1}/{max_retries}): {last_error}")

        if attempt < max_retries - 1:
            wait_time = 2 ** attempt
            print(f"  Retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError(f"API failed after {max_retries} attempts: {last_error}")


def extract_score(content: str) -> Optional[float]:
    matches = re.findall(r"####\s*([0-9]+(?:\.[0-9]+)?)", content)
    if not matches:
        return None
    score = float(matches[-1])
    return max(0.0, min(4.0, score))


class ActionConsistencyEvaluator:

    def __init__(self, cfg: APIConfig):
        if not cfg.base_url:
            raise ValueError("APIConfig.base_url is empty")
        if not cfg.api_key:
            raise ValueError("APIConfig.api_key is empty")
        self.cfg = cfg
        self.prompt_msg = PROMPT_TEMPLATE.replace("$DESC", prompt)

    def evaluate_video(self, video_path: str) -> Dict[str, Any]:
        print(f"  Evaluating: {video_path}")

        video_b64 = video_to_base64(video_path)

        content = [
            {"type": "text", "text": self.prompt_msg},
            {
                "type": "input_audio",
                "input_audio": {
                    "format": "video/mp4",
                    "data": video_b64,
                },
            },
        ]

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 60000,
        }

        max_retries = 3
        last_error = None

        for attempt in range(max_retries):
            try:
                result = call_api_with_retry(
                    url, headers, payload, self.cfg.timeout_sec, max_retries=1,
                )
                response_text = result["choices"][0]["message"]["content"].strip()

                score = extract_score(response_text)
                if score is None:
                    raise ValueError(
                        f"Failed to parse score from response: {response_text[:200]}..."
                    )

                return {
                    "score": score,
                    "response": response_text,
                    "video_path": video_path,
                }

            except (RuntimeError, ValueError, KeyError) as e:
                last_error = str(e)
                print(f"  Attempt {attempt + 1}/{max_retries} failed: {last_error}")

                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  Retrying in {wait_time}s...")
                    time.sleep(wait_time)

        return {"score": None, "error": last_error, "video_path": video_path}


def main():
    parser = argparse.ArgumentParser(description="Action Consistency Evaluation")

    parser.add_argument(
        "--txt_dir", type=str,
        default=str(Path(__file__).resolve().parents[2] / "Path" / "Video_Path" / "Action Consistency"),
    )
    parser.add_argument("--out_dir", type=str, default="Score_v1")
    parser.add_argument(
        "--eval_rounds", type=int, default=3,
        help="Number of repeated evaluations per video, averaging scores from multiple rounds",
    )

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

    cfg = APIConfig(
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        model=args.llm_model,
    )

    evaluator = ActionConsistencyEvaluator(cfg)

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
        scores: List[float] = []

        eval_rounds = args.eval_rounds

        for vp in videos:
            stem = _safe_stem(Path(vp).name)
            try:
                print(f"【Processing】 {vp} (rounds={eval_rounds})")
                round_results: List[Dict[str, Any]] = []
                for r in range(eval_rounds):
                    if eval_rounds > 1:
                        print(f"  Round {r + 1}/{eval_rounds}")
                    result = evaluator.evaluate_video(vp)
                    result["round"] = r + 1
                    round_results.append(result)

                round_scores = [
                    rr["score"] for rr in round_results if rr.get("score") is not None
                ]
                failed_rounds = [
                    rr for rr in round_results if rr.get("score") is None
                ]

                if round_scores:
                    final_score = float(np.mean(round_scores)) / 4.0
                    scores.append(final_score)
                    lines.append(f"{stem},{final_score:.4f},{vp}")
                    print(
                        f"  Final score: {final_score:.4f} "
                        f"({len(round_scores)}/{eval_rounds} rounds succeeded)"
                    )
                else:
                    error_msg = (
                        failed_rounds[0].get("error", "unknown error")
                        if failed_rounds
                        else "unknown error"
                    )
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
                json_path.write_text(
                    json.dumps(json_data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

            except Exception as e:
                print(f"Error processing {vp}: {e}")
                lines.append(f"{stem},ERROR:{e},{vp}")

        lines.append("")
        if scores:
            lines.append(
                f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.4f} (n={len(scores)})"
            )
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{model_stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
