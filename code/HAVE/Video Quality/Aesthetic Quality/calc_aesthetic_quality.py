"""
===============================================================================
Aesthetic Quality (VBench / LAION Aesthetic Predictor) Scoring
===============================================================================

Calculate "aesthetic quality" metrics for each video:
- Use CLIP (ViT-L/14) to extract per-frame image features
- Use LAION aesthetic prediction head (sa_0_4_vit_l_14_linear) for scoring, normalized to [0, 1]
- Average scores across all frames as the video's final score

Core evaluation logic directly reuses VBench package (vbench.aesthetic_quality), this file only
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
from vbench.aesthetic_quality import get_aesthetic_model, laion_aesthetic  # noqa: E402


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_aesthetic(
    video_path: str,
    *,
    aesthetic_model,
    clip_model,
    device: str,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    # laion_aesthetic accepts video_list, evaluate per video to isolate errors
    _, video_results = laion_aesthetic(
        aesthetic_model, clip_model, [str(vp)], device
    )
    score = float(video_results[0]["video_results"])
    return {"video_name": video_name, "score": score}


# =============================================================================
# Args + main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(_HAVE_ROOT / "Path" / "Video_Path" / "Aesthetic Quality"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # CLIP ViT-L/14: use local weights if available, otherwise fallback to clip auto-download model name
    _vit_local = _VBENCH_ROOT / "pretrained" / "clip_model" / "ViT-L-14.pt"
    p.add_argument("--vit_path", type=str,
                   default=str(_vit_local) if _vit_local.is_file() else "ViT-L/14")
    # Aesthetic prediction head weights directory (contains sa_0_4_vit_l_14_linear.pth)
    p.add_argument("--aes_dir", type=str,
                   default=str(_VBENCH_ROOT / "pretrained" / "aesthetic_model" / "emb_reader"))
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

    # Load models ONCE
    print("Loading aesthetic + CLIP models...")
    aesthetic_model = get_aesthetic_model(args.aes_dir).to(args.device)
    clip_model, _ = clip.load(args.vit_path, device=args.device)
    print("Models loaded successfully.\n")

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
                r = evaluate_video_aesthetic(
                    video_path=str(vp),
                    aesthetic_model=aesthetic_model,
                    clip_model=clip_model,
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
