"""
===============================================================================
Background Consistency (VBench / CLIP) Scoring
===============================================================================

Calculate "background consistency" metrics for each video:
- Use CLIP (ViT-B/32) to extract per-frame image features
- Calculate cosine similarity between each frame and the first frame, and between each frame and the previous frame, then average
- Average across all frame pairs within a video as the video's final score

Core evaluation logic directly reuses VBench package (vbench.background_consistency), this file only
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

import clip  # noqa: E402
from vbench.background_consistency import background_consistency  # noqa: E402


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_background(
    video_path: str,
    *,
    clip_model,
    preprocess,
    device: str,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    # background_consistency accepts video_list, evaluate per video to isolate errors
    # read_frame=False: directly read frames from mp4
    _, video_results = background_consistency(
        clip_model, preprocess, [str(vp)], device, read_frame=False
    )
    # video_results is already the average of per-frame (sim_pre + sim_fir)/2, cosine similarity is
    # truncated by max(0.0, .) with upper bound of 1, so it falls within [0, 1]. Explicit clamp here to prevent floating point drift.
    score = float(np.clip(video_results[0]["video_results"], 0.0, 1.0))
    return {"video_name": video_name, "score": score}


# =============================================================================
# Args + main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(_HAVE_ROOT / "Path" / "Video_Path" / "Background Consistency"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # CLIP ViT-B/32: use local weights if available, otherwise fallback to clip auto-download model name
    _vit_local = _VBENCH_ROOT / "pretrained" / "clip_model" / "ViT-B-32.pt"
    p.add_argument("--vit_path", type=str,
                   default=str(_vit_local) if _vit_local.is_file() else "ViT-B/32")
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

    # Load CLIP model ONCE
    print("Loading CLIP model...")
    clip_model, preprocess = clip.load(args.vit_path, device=args.device)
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
                r = evaluate_video_background(
                    video_path=str(vp),
                    clip_model=clip_model,
                    preprocess=preprocess,
                    device=args.device,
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
