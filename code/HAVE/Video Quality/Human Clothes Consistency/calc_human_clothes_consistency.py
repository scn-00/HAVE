"""
===============================================================================
Human Clothes Consistency (VBench-2.0 / LLaVA-Video-7B-Qwen2) Scoring
===============================================================================

Calculate "human clothes consistency" metrics for each video:
- Use LLaVA-Video multimodal large model to ask 3 yes/no questions on sampled frames:
  1) Is there only one person throughout? (otherwise the video is invalid, mark as -1)
  2) Is it the same person throughout?
  3) Are the clothes (color, texture) consistent throughout?
- If both latter questions are yes, mark as 1, otherwise 0; invalid videos marked as -1 (not included in aggregation)

Core evaluation logic directly reuses VBench-2.0 package (vbench2.human_clothes), this file only
handles input/output format to match Audio Quality/Purity/calc_purity.py.

Note: This dimension depends on VBench-2.0's third_party (LLaVA_NeXT) and LLaVA-Video-7B large model,
not self-contained in a single file. Model weights default to VBench/pretrained.

Input: --txt_dir points to a directory containing .txt files with video path lists (one video absolute path per line)
Output: Score/ directory with score_{list_name}.txt
===============================================================================
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch

# Add VBench-2.0 package to sys.path to directly reuse its implementation
_HAVE_ROOT = Path(__file__).resolve().parents[2]
_VBENCH_ROOT = _HAVE_ROOT / "Video Quality" / "VBench"
_VBENCH2_ROOT = _VBENCH_ROOT / "VBench-2.0"
if str(_VBENCH2_ROOT) not in sys.path:
    sys.path.insert(0, str(_VBENCH2_ROOT))

# LLaVA_NeXT internal code uses top-level import (`from llava.xxx import ...`),
# need to add LLaVA_NeXT directory to sys.path so `llava` can be resolved as a top-level package.
_LLAVA_NEXT_ROOT = _VBENCH2_ROOT / "vbench2" / "third_party" / "LLaVA_NeXT"
if str(_LLAVA_NEXT_ROOT) not in sys.path:
    sys.path.insert(0, str(_LLAVA_NEXT_ROOT))

from vbench2.third_party.LLaVA_NeXT.llava.model.builder import load_pretrained_model  # noqa: E402
from vbench2.human_clothes import LLaVA_Video  # noqa: E402


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_clothes(
    video_path: str,
    *,
    model,
    tokenizer,
    image_processor,
    device: str,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    # LLaVA_Video accepts prompt_dict_ls, wrap per video to isolate errors.
    # When the video is invalid (first question "is there only one person" answered no),
    # the original function has valid_num=0, causing ZeroDivisionError at final_score/valid_num —
    # semantically this is an invalid video, normalize to score=-1 (consistent with invalid video
    # handling in original batch logic, not included in aggregation).
    try:
        _, video_results = LLaVA_Video(
            [{"video_list": [str(vp)]}], model, tokenizer, image_processor, device
        )
        score = float(video_results[0]["video_results"])  # may be -1 (invalid video)
    except ZeroDivisionError:
        score = -1.0
    return {"video_name": video_name, "score": score}


# =============================================================================
# Args + main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(_HAVE_ROOT / "Path" / "Video_Path" / "Human Clothes Consistency"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # LLaVA-Video-7B-Qwen2 weights: use local if available, otherwise fallback to HuggingFace repo id
    _llava_local = _VBENCH_ROOT / "pretrained" / "LLaVA-Video-7B-Qwen2"
    p.add_argument("--llava_path", type=str,
                   default=str(_llava_local) if _llava_local.is_dir()
                   else "lmms-lab/LLaVA-Video-7B-Qwen2")
    # Attention implementation: default sdpa (PyTorch native, no need to install flash_attn separately).
    # Original VBench-2.0 defaults to flash_attention_2, but it depends on flash_attn package requiring separate compilation.
    p.add_argument("--attn_impl", type=str, default="sdpa",
                   choices=["sdpa", "eager", "flash_attention_2"])
    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = [f for f in sorted(txt_dir.glob("*.txt")) if not f.name.startswith("score_")]
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load LLaVA-Video model ONCE
    print("Loading LLaVA-Video model...")
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.llava_path, None, "llava_qwen",
        torch_dtype="bfloat16", device_map="auto",
        attn_implementation=args.attn_impl,
    )
    model.eval()
    print("Model loaded successfully.\n")

    for txt_file in txt_files:
        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = ["video,score,video_path"]
        scores = []  # only count valid videos (score != -1)

        for vp in videos:
            try:
                r = evaluate_video_clothes(
                    video_path=str(vp),
                    model=model,
                    tokenizer=tokenizer,
                    image_processor=image_processor,
                    device=args.device,
                )
                if r["score"] != -1:
                    scores.append(r["score"])
                lines.append(f'{r["video_name"]},{r["score"]:.6f},{vp}')
                print(f"[OK] {r['video_name']} -> score={r['score']:.4f}")
            except Exception as e:
                video_name = Path(vp).stem
                lines.append(f'{video_name},ERROR,{vp}')
                print(f"[ERROR] {video_name}: {e}")

        lines.append("")
        if scores:
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.6f} (n={len(scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
