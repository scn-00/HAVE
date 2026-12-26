# calc_text_video_style_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Text-Video Style Consistency):
# Evaluates the consistency between "actual visual style" of generated videos
# and "style tag specified in the script".
# That is: whether the rendering style required by the script (e.g. [Watercolor painting style],
# [16-bit Pixel Art Style], [Cyberpunk Anime style]) is truly reflected in the generated video frames.
#
# This implementation is refactored from VBench's appearance_style.py:
#   - Uses OpenAI CLIP (ViT-B/32) as image-text alignment model.
#   - Like appearance_style, style is a judgment on "frame-by-frame static images" (style spans
#     entire video, doesn't change over time), thus calculates CLIP image-text similarity for
#     each sampled frame and averages across frames, rather than segment-level video encoding
#     like Text-Video Consistency.
#
# 1. Style Text Preparation (prerequisite step, completed by get_text.py):
#    Extract style tag for each video from id_prompt.csv using LLM, output as
#    text_video_style.json: {"111": "Watercolor painting style", ...}.
#    Each video corresponds to only one style description (no Shot segmentation).
#
# 2. Frame Sampling and Per-frame Similarity (following appearance_style approach):
#    - Uniformly sample num_frames frames from video.
#    - Use CLIP preprocess to encode each frame as image embedding.
#    - Use CLIP text encoder to encode style description as text embedding.
#    - Calculate logits_per_text / 100 for each frame (i.e. CLIP cosine similarity, range ~[-1, 1]).
#    - Video score = average of all frame similarities.
#      * Design rationale: Style is a global attribute that should span every frame, thus averaging
#        all sampled frames rather than Top-K (differs from content-type metrics like Text-Video /
#        Text-Audio that use Top-K).
#
# 3. Value Range:
#    - CLIP cosine similarity raw range approximately [-1, 1], normalized to [0, 1] via (score + 1) / 2.
#    - 0.5 corresponds to cosine similarity 0 (orthogonal/unrelated), closer to 1 indicates better style match.
# ---------------------------------------------------------------------
# Code Description:
#
# Input:
#   - --txt_dir: Video path list directory, each .txt file contains one video absolute path per line
#     (consistent with calc_purity.py data loading approach, each .txt corresponds to one model)
#   - --text_video_style_json: Style text data file (default text_video_style.json)
#
# Processing flow:
#   Load CLIP model (once) -> iterate txt files -> uniformly sample frames per video ->
#   calculate image-text similarity per frame -> frame average -> normalization -> output scores
#
# Output:
#   - Under Score/ directory, generate score_{name}.txt per txt filename
#     Format: video, score, video_path
#     Append average score of all videos at the end.
#
# Environment dependencies:
#   - pip install numpy torch opencv-python pillow ftfy regex
#   - CLIP model loaded via download_load_model.load_clip_from_dir
#
# Key parameter defaults:
#   - num_frames: 8 (number of frames uniformly sampled per video)
#   - device: auto-select cuda / cpu
# ---------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import clip
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from download_load_model import load_clip_from_dir

SCRIPT_DIR = Path(__file__).resolve().parent
TEXT_VIDEO_STYLE_JSON = SCRIPT_DIR / "text_video_style.json"


# ============================================================
# Frame sampling
# ============================================================
def parse_video_id(filename: str) -> str:
    stem = Path(filename).stem
    dot_pos = stem.find(".")
    if dot_pos != -1:
        return stem[:dot_pos]
    return stem


def read_sampled_frames(video_path: str, num_frames: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # Fallback: decode all frames when frame count is unavailable.
        frames_bgr = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_bgr.append(frame)
        cap.release()
        if not frames_bgr:
            raise RuntimeError(f"No frames decoded from: {video_path}")
        idx = np.linspace(0, len(frames_bgr) - 1, num_frames).astype(int)
        sel = [frames_bgr[i] for i in idx]
        return [Image.fromarray(f[:, :, ::-1]) for f in sel]

    idx = np.linspace(0, total - 1, num_frames).astype(int)
    images = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        images.append(Image.fromarray(frame[:, :, ::-1]))
    cap.release()
    if not images:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    return images


# ============================================================
# Video-level scoring (CLIP per-frame text-image similarity)
# ============================================================
@torch.no_grad()
def calc_video_score(
    video_path: str,
    style_text: str,
    clip_model,
    preprocess,
    device: torch.device,
    num_frames: int = 8,
) -> Optional[float]:
    if not style_text:
        return None

    images = read_sampled_frames(video_path, num_frames)

    text = clip.tokenize([style_text]).to(device)

    sims = []
    for image in images:
        img = preprocess(image).unsqueeze(0).to(device)
        logits_per_image, logits_per_text = clip_model(img, text)
        cur_sim = float(logits_per_text[0][0].cpu()) / 100.0
        sims.append(cur_sim)

    if not sims:
        return None

    raw = float(np.mean(sims))
    return (raw + 1.0) / 2.0


# ============================================================
# Main
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(SCRIPT_DIR.parents[1] / "Path" / "Video_Path" / "Text-Video Style Consistency"))
    p.add_argument("--text_video_style_json", type=str, default=str(TEXT_VIDEO_STYLE_JSON))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--num_frames", type=int, default=8)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    # Step 1: Load style text data
    with open(args.text_video_style_json, "r", encoding="utf-8") as f:
        text_map: Dict[str, str] = json.load(f)
    text_map = {str(k): v for k, v in text_map.items()}
    print(f"Loaded {len(text_map)} style entries from {args.text_video_style_json}")

    # Step 1: Load CLIP model (once)
    print("Loading CLIP model...")
    clip_model, preprocess = load_clip_from_dir(device=device_str)
    clip_model.eval()
    print(f"CLIP model loaded. Device: {device_str}")

    # Step 2: Process each txt file
    txt_files = [f for f in sorted(txt_dir.glob("*.txt")) if not f.name.startswith("score_")]
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    print(f"Found {len(txt_files)} video list files\n")

    for txt_file in txt_files:
        print(f"=====================================")
        print(f"Processing: {txt_file.name}")
        print(f"=====================================")

        video_paths = [ln.strip() for ln in txt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not video_paths:
            print(f"Empty list, skipping\n")
            continue

        lines = ["video,score,video_path"]
        all_scores: List[float] = []

        for idx, vp in enumerate(video_paths):
            vid = parse_video_id(Path(vp).name)
            style_text = text_map.get(vid)

            if not style_text:
                print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: NO STYLE TEXT (id={vid})")
                lines.append(f"{Path(vp).stem},,{vp}")
                continue

            try:
                score = calc_video_score(
                    video_path=vp,
                    style_text=style_text,
                    clip_model=clip_model,
                    preprocess=preprocess,
                    device=device,
                    num_frames=args.num_frames,
                )

                if score is not None:
                    all_scores.append(score)
                    lines.append(f"{Path(vp).stem},{score:.6f},{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: score={score:.6f}")
                else:
                    lines.append(f"{Path(vp).stem},,{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: NO SCORE")

            except Exception as e:
                lines.append(f"{Path(vp).stem},,{vp} ERROR: {str(e).replace(',', ';')}")
                print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: ERROR {e}")

        lines.append("")
        if all_scores:
            avg = float(np.mean(all_scores))
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {avg:.6f} (n={len(all_scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_path = out_dir / f"score_{txt_file.stem}.txt"
        score_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_path}\n")

    print("All done.")


if __name__ == "__main__":
    main()


