# calc_text_video_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Text-Video Consistency):
# Evaluates the semantic consistency between "actual visual content" in generated videos
# and "visual content described in the script".
# Uses ViCLIP as cross-modal alignment model to measure whether each video segment
# faithfully reproduces the corresponding text description.
#
# 1. Video Frame Sampling & Segmentation:
#    Since ViCLIP single input is fixed at fnum=8 frames (approximately 1~2 seconds local window),
#    it cannot cover entire 8~10 second video content at once. Thus adopting multi-segment sampling strategy:
#    - Decode all video frames sequentially.
#    - Divide all frames evenly into M equal-length segments (M controlled by n_segments, default 4).
#      Segment length adapts to total frame count, no need to know duration or frame rate in advance.
#    - Within each segment, uniformly sample fnum=8 frames to construct ViCLIP input tensor.
#    - Design rationale: Through 4 segments × 8 frames = 32 frames distributed sampling, can cover
#      beginning, middle, end of video, avoiding "blind spots" from single 8-frame sampling
#      (e.g. only seeing beginning while missing key frames at the end).
#
# 2. Text-Video Matching:
#    Each prompt-generated video corresponds to two text descriptions (Shot 1 / Shot 2),
#    describing expected visual content of first half and second half respectively.
#    Score each shot's text independently:
#    - Encode shot text as text embedding via ViCLIP text encoder.
#    - Calculate cosine similarity between each of the M segments' video embeddings and this text embedding,
#      obtaining M similarity values.
#    - Top-K selection strategy (topk, default 2):
#      * Don't average all M similarities, only take the highest K and average them.
#      * Design rationale: Visual content described by text usually concentrates in certain time period
#        of the video, not uniformly distributed throughout. For example, Shot 1 described visuals
#        mainly appear in first half; if averaging all 4 segments, low similarity from second half
#        would unfairly pull down the score. Top-K is equivalent to "finding the most matching segment
#        in the video for this description", more accurately measuring "whether video generated this content".
#
# 3. Video-level Aggregation:
#    - Equal weight average of Shot 1 and Shot 2 scores: raw = 0.5 * score_1 + 0.5 * score_2.
#    - If a shot's text is empty, degrade to single shot score.
#    - Normalize to [0, 1]: score = (raw + 1) / 2.
#      * ViCLIP cosine similarity raw range is [-1, 1], after linear mapping 0 represents completely
#        unrelated, 1 represents perfect match.
#
# 4. Batch Processing & Output:
#    - Read multiple .txt files from txt_dir, each file contains video path list for one model.
#    - Parse ID from video filename (e.g. "1.Seedance2.mp4" → ID "1"),
#      and look up corresponding Shot 1 / Shot 2 text descriptions for this ID via text_video.json.
#    - Calculate score for each video, supporting checkpoint resume and error tolerance.
#    - Output one score_{model}.txt per model, containing:
#      * Per-video line: video, score, video_path
#      * Summary line: ALL_VIDEOS_AVG_SCORE = xxx (n=xxx)
# ---------------------------------------------------------------------
# Code Description:
#
# Input:
#   - --txt_dir: Folder containing video path lists (each .txt corresponds to one model)
#   - --text_video_json: text_video.json path (ID → [shot_1_desc, shot_2_desc] mapping)
#
# Processing flow:
#   Iterate all .txt in txt_dir → decode all frames per video → segment sampling → ViCLIP encoding →
#   calculate Top-K cosine similarity per shot → equal weight average + normalization → output score.txt
#
# Output:
#   - score_{model}.txt under Score/ directory, format:
#     video, score, video_path
#     + ALL_VIDEOS_AVG_SCORE summary statistics
#
# Environment dependencies:
#   - pip install numpy torch opencv-python
#   - ViCLIP model loaded via HAVE.download_load_model
#
# Key parameters:
#   - --n_segments (default 4): Number of video segments, larger means denser coverage but slower computation
#   - --fnum (default 8): Frames sampled per segment, must match ViCLIP input specification
#   - --topk (default 2): Average the highest few segments per shot
#   - --size (default 224): ViCLIP input resolution
# ---------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from download_load_model import load_viclip_from_dir

SCRIPT_DIR = Path(__file__).resolve().parent
TEXT_VIDEO_JSON = SCRIPT_DIR / "text_video.json"


# ============================================================
# ViCLIP helpers
# ============================================================
V_MEAN = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
V_STD = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)


def _normalize_img(data: np.ndarray) -> np.ndarray:
    return (data / 255.0 - V_MEAN) / V_STD


def _pool_feat_to_2d(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2:
        return x
    if x.dim() == 3:
        return x.mean(dim=1)
    if x.dim() == 1:
        return x.unsqueeze(0)
    raise ValueError(f"Unsupported feat shape: {tuple(x.shape)}")


def frames2tensor(
    frames_bgr: List[np.ndarray],
    fnum: int = 8,
    target_size: Tuple[int, int] = (224, 224),
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    n = len(frames_bgr)
    if n < fnum:
        idx = list(range(n)) + [n - 1] * (fnum - n)
    else:
        idx = np.linspace(0, n - 1, fnum).astype(int).tolist()

    selected = [cv2.resize(frames_bgr[i][:, :, ::-1], target_size) for i in idx]
    tube = [np.expand_dims(_normalize_img(x), axis=(0, 1)) for x in selected]
    tube = np.concatenate(tube, axis=1)
    tube = np.transpose(tube, (0, 1, 4, 2, 3))
    return torch.from_numpy(tube).to(device, non_blocking=True).float()


def read_all_frames(video_path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    return frames


def segment_indices(total_frames: int, n_segments: int, fnum: int) -> List[np.ndarray]:
    if total_frames <= 0:
        return []
    segs = []
    for s in range(n_segments):
        start = int(total_frames * s / n_segments)
        end = int(total_frames * (s + 1) / n_segments) - 1
        end = max(end, start)
        idx = np.linspace(start, end, fnum).astype(int)
        segs.append(idx)
    return segs


def parse_video_id(filename: str) -> str:
    stem = Path(filename).stem
    dot_pos = stem.find(".")
    if dot_pos != -1:
        return stem[:dot_pos]
    return stem


# ============================================================
# Shot-level scoring
# ============================================================
@torch.no_grad()
def calc_shot_score(
    all_frames: List[np.ndarray],
    text: str,
    clip,
    tokenizer,
    device: torch.device,
    n_segments: int = 4,
    fnum: int = 8,
    target_size: Tuple[int, int] = (224, 224),
    topk: int = 2,
) -> Optional[float]:
    if not text:
        return None

    total = len(all_frames)
    seg_idx_list = segment_indices(total, n_segments, fnum)
    if not seg_idx_list:
        return None

    text_feat_d = {}
    clip.get_text_features(text, tokenizer, text_feat_d)
    text_emb = text_feat_d[text]
    text_emb = _pool_feat_to_2d(text_emb)
    text_emb = F.normalize(text_emb, dim=-1)

    similarities = []
    for idx in seg_idx_list:
        frames = [all_frames[i] for i in idx if i < total]
        if len(frames) < 1:
            continue
        vid_tensor = frames2tensor(frames, fnum=fnum, target_size=target_size, device=device)
        vid_emb = clip.get_vid_features(vid_tensor)
        vid_emb = _pool_feat_to_2d(vid_emb)
        vid_emb = F.normalize(vid_emb, dim=-1)
        sim = float((vid_emb @ text_emb.t()).squeeze().detach().cpu().item())
        similarities.append(sim)

    if not similarities:
        return None

    sorted_sims = sorted(similarities, reverse=True)
    selected = sorted_sims[:topk]
    return float(np.mean(selected))


# ============================================================
# Video-level scoring
# ============================================================
def calc_video_score(
    video_path: str,
    shot_1_text: str,
    shot_2_text: str,
    clip,
    tokenizer,
    device: torch.device,
    n_segments: int = 4,
    fnum: int = 8,
    target_size: Tuple[int, int] = (224, 224),
    topk: int = 2,
) -> Optional[float]:
    all_frames = read_all_frames(video_path)

    score_1 = calc_shot_score(all_frames, shot_1_text, clip, tokenizer, device,
                              n_segments, fnum, target_size, topk)
    score_2 = calc_shot_score(all_frames, shot_2_text, clip, tokenizer, device,
                              n_segments, fnum, target_size, topk)

    if score_1 is not None and score_2 is not None:
        raw = 0.5 * score_1 + 0.5 * score_2
    elif score_1 is not None:
        raw = score_1
    elif score_2 is not None:
        raw = score_2
    else:
        return None

    return (raw + 1.0) / 2.0


# ============================================================
# Main
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(SCRIPT_DIR.parents[1] / "Path" / "Video_Path" / "Text-Video Consistency"))
    p.add_argument("--text_video_json", type=str, default=str(TEXT_VIDEO_JSON))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--n_segments", type=int, default=4)
    p.add_argument("--fnum", type=int, default=8)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--topk", type=int, default=2)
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

    with open(args.text_video_json, "r", encoding="utf-8") as f:
        text_map: Dict[str, List[str]] = json.load(f)
    print(f"Loaded {len(text_map)} text entries from {args.text_video_json}")

    print("Loading ViCLIP model...")
    clip, tokenizer = load_viclip_from_dir()
    clip = clip.to(device)
    clip.eval()
    print(f"ViCLIP model loaded. Device: {device_str}")

    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    print(f"Found {len(txt_files)} video list files\n")
    target_size = (args.size, args.size)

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
            text_entry = text_map.get(vid)

            if text_entry is None:
                print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: NO TEXT (id={vid})")
                lines.append(f"{Path(vp).stem},,{vp}")
                continue

            shot_1_text = text_entry[0] if len(text_entry) > 0 else ""
            shot_2_text = text_entry[1] if len(text_entry) > 1 else ""

            try:
                score = calc_video_score(
                    video_path=vp,
                    shot_1_text=shot_1_text,
                    shot_2_text=shot_2_text,
                    clip=clip,
                    tokenizer=tokenizer,
                    device=device,
                    n_segments=args.n_segments,
                    fnum=args.fnum,
                    target_size=target_size,
                    topk=args.topk,
                )

                if score is not None:
                    all_scores.append(score)
                    lines.append(f"{Path(vp).stem},{score:.6f},{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: score={score:.6f}")
                else:
                    lines.append(f"{Path(vp).stem},,{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: BOTH SHOTS EMPTY")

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
