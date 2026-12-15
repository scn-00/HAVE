"""
===============================================================================
Image / Imaging Quality (VBench / MUSIQ) Scoring
===============================================================================

Calculate "imaging quality" metrics for each video:
- Use MUSIQ (SPAQ pretrained) to score technical quality per frame
- Average across all frames and normalize to [0, 1] (divide by 100) as the video's final score

Core evaluation logic directly reuses VBench package (vbench.imaging_quality), this file only
handles input/output format to match Audio Quality/Purity/calc_purity.py.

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

# Add VBench package to sys.path to directly reuse its implementation
_HAVE_ROOT = Path(__file__).resolve().parents[2]
_VBENCH_ROOT = _HAVE_ROOT / "Video Quality" / "VBench"
if str(_VBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_VBENCH_ROOT))

from pyiqa.archs.musiq_arch import MUSIQ  # noqa: E402
from vbench.imaging_quality import technical_quality  # noqa: E402


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_imaging(
    video_path: str,
    *,
    model,
    device: str,
    preprocess_mode: str,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    # technical_quality accepts video_list, evaluate per video to isolate errors.
    # Per-video video_results is unnormalized MUSIQ raw score (approx. 0~100), divide by 100 here
    # to match aggregated score normalization, falling to [0, 1].
    _, video_results = technical_quality(
        model, [str(vp)], device,
        imaging_quality_preprocessing_mode=preprocess_mode,
    )
    score = float(video_results[0]["video_results"]) / 100.0
    return {"video_name": video_name, "score": score}


# =============================================================================
# Args + main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(_HAVE_ROOT / "Path" / "Video_Path" / "Image Quality"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # MUSIQ (SPAQ) weights
    p.add_argument("--model_path", type=str,
                   default=str(_VBENCH_ROOT / "pretrained" / "pyiqa_model" / "musiq_spaq_ckpt-358bb6af.pth"))
    p.add_argument("--preprocess_mode", type=str, default="longer",
                   choices=["shorter", "shorter_centercrop", "longer", "None"])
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

    # Load MUSIQ model ONCE
    print("Loading MUSIQ model...")
    model = MUSIQ(pretrained_model_path=args.model_path)
    model.to(args.device)
    model.training = False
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
        scores = []

        for vp in videos:
            try:
                r = evaluate_video_imaging(
                    video_path=str(vp),
                    model=model,
                    device=args.device,
                    preprocess_mode=args.preprocess_mode,
                )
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
