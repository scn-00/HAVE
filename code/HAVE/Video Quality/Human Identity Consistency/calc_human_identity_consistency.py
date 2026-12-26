"""
===============================================================================
Human Identity Consistency (VBench-2.0 / RetinaFace + ArcFace) Scoring
===============================================================================

Calculate "human identity consistency" metrics for each video:
- RetinaFace detects faces per frame (requires exactly one face throughout, otherwise the frame is invalid)
- ArcFace extracts face features and calculates cosine similarity with the first frame's features
- Frames with similarity above threshold are marked as "consistent frames", score = consistent frames / valid frames
- Videos with fewer than mini_frame(=20) valid frames are marked as -1 (invalid, not included in aggregation)

Core evaluation logic directly reuses VBench-2.0 package (vbench2.human_identity), this file only
handles input/output format to match Audio Quality/Purity/calc_purity.py.

Note: This dimension depends on VBench-2.0's third_party (arcface) and retinaface packages,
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

from torch.utils import model_zoo  # noqa: E402
from retinaface.predict_single import Model  # noqa: E402
from vbench2.third_party.arcface.models import resnet_face18  # noqa: E402
from vbench2.human_identity import evaluate_id_consistency  # noqa: E402


# =============================================================================
# Model loading (once)
# =============================================================================
def load_models(device: str, arcface_ckpt: str):
    url = ("https://github.com/ternaus/retinaface/releases/download/0.01/"
           "retinaface_resnet50_2020-07-20-f168fae3c.zip")
    retina_state_dict = model_zoo.load_url(url, progress=True, map_location="cpu")
    retina_model = Model(max_size=2048, device=device)
    retina_model.load_state_dict(retina_state_dict)

    model = resnet_face18(use_se=False)
    state_dict = torch.load(arcface_ckpt, map_location="cpu")
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.to(device).eval()
    return retina_model, model


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_identity(
    video_path: str,
    *,
    retina_model,
    model,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    # evaluate_id_consistency accepts prompt_dict_ls, wrap per video to isolate errors.
    # When valid frames are insufficient (mini_frame=20) or no single face detected throughout,
    # the original function has num=0, causing ZeroDivisionError at score/num — semantically
    # this is an invalid video, normalize to score=-1 (consistent with invalid video handling
    # in original logic, not included in aggregation).
    try:
        _, video_results = evaluate_id_consistency(
            [{"video_list": [str(vp)]}], retina_model, model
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
                   default=str(_HAVE_ROOT / "Path" / "Video_Path" / "Human Identity Consistency"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # ArcFace (resnet18) weights
    p.add_argument("--arcface_ckpt", type=str,
                   default=str(_VBENCH_ROOT / "pretrained" / "arcface" / "resnet18_110.pth"))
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
    print("Loading RetinaFace + ArcFace models...")
    retina_model, model = load_models(args.device, args.arcface_ckpt)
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
        scores = []  # only count valid videos (score != -1)

        for vp in videos:
            try:
                r = evaluate_video_identity(
                    video_path=str(vp),
                    retina_model=retina_model,
                    model=model,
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
