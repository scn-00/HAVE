#!/usr/bin/env python3
"""
TransNetV2 Video Scene Segmentation Tool

Output Structure:
Read video list txt files from subdirectories under Path/Video_Path,
and mirror them to Path/Shot_Path with scene boundaries.

Output Header (first line):
video,scenes,video_path

Data Row Format:
video,scenes,video_path
Example:
1.kling_3_0.mp4,"[0.000, 5.240], [5.240, 12.120]",<DATASET_ROOT>/videos/1.kling_3_0.mp4
"""
import cv2
import csv
import numpy as np
import torch
import argparse
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent)) 
from download_load_model import load_transnetv2_from_dir


def extract_frames_with_fps(video_path, target_size=(48, 27)):
    """Extract video frames and get FPS (safely handle edge cases)"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video file")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tw, th = target_size

    # Preallocate to reduce list->ndarray copy overhead; fall back to overflow on incorrect frame count.
    prealloc = np.empty((frame_count, th, tw, 3), dtype=np.uint8) if frame_count > 0 else None
    frames = []
    overflow = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if prealloc is not None and idx < frame_count:
            prealloc[idx] = frame
        elif prealloc is not None:
            overflow.append(frame)
        else:
            frames.append(frame)
        idx += 1
    cap.release()

    if idx == 0:
        raise ValueError("Video has no valid frames")

    if prealloc is not None:
        frames_np = prealloc[:idx]
        if overflow:
            frames_np = np.concatenate([frames_np, np.asarray(overflow, dtype=np.uint8)], axis=0)
    else:
        frames_np = np.asarray(frames, dtype=np.uint8)

    fps = fps if fps > 0 and np.isfinite(fps) else 25.0
    return frames_np, max(fps, 1.0)


def predict_video(model, frames, window=100, stride=50, batch_size=32, device="cuda"):
    """Sliding window prediction (take max prediction in overlapping regions)"""
    n_frames = len(frames)
    predictions = np.zeros(n_frames, dtype=np.float32)

    starts = list(range(0, n_frames, stride))
    for b in range(0, len(starts), batch_size):
        batch_starts = starts[b:b + batch_size]
        bsz = len(batch_starts)
        batch_frames = np.zeros((bsz, window, 27, 48, 3), dtype=np.uint8)
        valid_lens = []

        for i, start in enumerate(batch_starts):
            end = min(start + window, n_frames)
            vlen = end - start
            valid_lens.append(vlen)
            batch_frames[i, :vlen] = frames[start:end]

        inp = torch.from_numpy(batch_frames).to(device, non_blocking=True)
        with torch.inference_mode():
            pred, _ = model(inp)
            pred = torch.sigmoid(pred).squeeze(-1).cpu().numpy()

        for i, start in enumerate(batch_starts):
            vlen = valid_lens[i]
            end = start + vlen
            predictions[start:end] = np.maximum(predictions[start:end], pred[i, :vlen])

    return predictions


def predictions_to_scenes(predictions, threshold=0.5):
    """Convert predictions to scene boundaries (frame index list)"""
    scenes = []
    start_frame = 0
    for i, prob in enumerate(predictions):
        if prob >= threshold:
            scenes.append([start_frame, i - 1])
            start_frame = i
    scenes.append([start_frame, len(predictions) - 1])
    return scenes


def merge_short_scenes_by_seconds(intervals, min_scene_sec=0.5):
    """
    Merge short scenes: if a segment's duration < min_scene_sec, merge it into adjacent scene
    intervals: List[(start_sec, end_sec)]
    """
    if not intervals:
        return intervals
    if len(intervals) == 1:
        return intervals

    merged = []
    for s, e in intervals:
        if not merged:
            merged.append([s, e])
            continue

        dur = e - s
        if dur < min_scene_sec:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < min_scene_sec:
        merged[1][0] = merged[0][0]
        merged = merged[1:]

    return [(a, b) for a, b in merged]


def _resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path.resolve()
    return (Path(__file__).resolve().parent / path).resolve()


def split_video_to_scenes(
    model,
    video_path,
    threshold=0.5,
    min_scene_sec=0.5,
    window=100,
    stride=50,
    batch_size=32,
    device="cuda",
):
    frames, fps = extract_frames_with_fps(str(video_path))
    preds = predict_video(
        model,
        frames,
        window=window,
        stride=stride,
        batch_size=batch_size,
        device=device,
    )
    scenes = predictions_to_scenes(preds, threshold)
    intervals_sec = [(start_f / fps, (end_f + 1) / fps) for start_f, end_f in scenes]
    intervals_sec = merge_short_scenes_by_seconds(intervals_sec, min_scene_sec=min_scene_sec)
    intervals_str = [f"[{s:.3f}, {e:.3f}]" for s, e in intervals_sec]
    return ", ".join(intervals_str), len(intervals_sec)


def collect_video_list_txts(video_path_root):
    return sorted(p for p in video_path_root.rglob("*.txt") if p.is_file())


def read_video_paths_from_txt(txt_path):
    video_paths = []
    with open(txt_path, "r", encoding="utf-8-sig") as f_in:
        for line in f_in:
            line = line.strip()
            if line:
                video_paths.append(Path(line).resolve())
    return video_paths



def process_to_shot_path(
    video_dir,
    video_path_root,
    shot_path_root,
    threshold=0.5,
    min_scene_sec=0.5,
    window=100,
    stride=50,
    batch_size=32,
    device="cuda",
    video_exts=(".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv"),
):
    """Process videos in video_dir first, then mirror Shot_Path according to Video_Path txt lists."""
    model = load_transnetv2_from_dir(device=device)

    video_dir = _resolve_path(video_dir)
    video_path_root = _resolve_path(video_path_root)
    shot_path_root = _resolve_path(shot_path_root)

    if not video_dir.exists():
        raise RuntimeError(f"video_dir not found: {video_dir}")
    if not video_path_root.exists():
        raise RuntimeError(f"video_path_root not found: {video_path_root}")

    exts_l = set(e.lower() for e in video_exts)
    video_paths = [
        p for p in sorted(video_dir.iterdir())
        if p.is_file() and p.suffix.lower() in exts_l
    ]
    if not video_paths:
        raise ValueError(f"No supported video files found in '{video_dir}' ({', '.join(sorted(exts_l))})")

    list_txts = collect_video_list_txts(video_path_root)
    if not list_txts:
        raise ValueError(f"No txt lists found in '{video_path_root}'")

    print(f"Found {len(video_paths)} videos, starting batch segmentation...\n")

    results = {}
    success_count = 0
    for vp in video_paths:
        abs_vid_path = str(vp.resolve())
        try:
            scenes_str, scene_count = split_video_to_scenes(
                model,
                vp,
                threshold=threshold,
                min_scene_sec=min_scene_sec,
                window=window,
                stride=stride,
                batch_size=batch_size,
                device=device,
            )
            success_count += 1
            print(f"OK {vp.name} | scenes: {scene_count}")
        except Exception:
            scenes_str = "ERROR"
            print(f"FAIL {vp.name}")
            import traceback
            traceback.print_exc()

        results[abs_vid_path] = {
            "video": vp.name,
            "scenes": scenes_str,
            "video_path": abs_vid_path,
        }

    print(f"\nFound {len(list_txts)} input txt files, starting to mirror write to Shot_Path...\n")

    written_count = 0
    missing_count = 0
    for src_txt in list_txts:
        rel_txt = src_txt.relative_to(video_path_root)
        out_txt = shot_path_root / rel_txt
        out_txt.parent.mkdir(parents=True, exist_ok=True)

        input_video_paths = read_video_paths_from_txt(src_txt)
        with open(out_txt, "w", encoding="utf-8", newline="") as f_out:
            writer = csv.writer(f_out)
            writer.writerow(["video", "scenes", "video_path"])
            for listed_path in input_video_paths:
                abs_listed_path = str(listed_path)
                row = results.get(abs_listed_path)
                if row is None:
                    missing_count += 1
                    writer.writerow([listed_path.name, "ERROR", abs_listed_path])
                else:
                    writer.writerow([row["video"], row["scenes"], row["video_path"]])

        written_count += 1
        print(f"WRITE {out_txt}")

    print(f"\n{'='*60}")
    print(f"Processing complete! Success: {success_count}/{len(video_paths)}")
    print(f"Output txt files: {written_count}")
    print(f"Video paths not found in video_dir results: {missing_count}")
    print(f"Output directory: {shot_path_root}")
    print(f"{'='*60}")
    return shot_path_root

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    _repo_root = SCRIPT_DIR.parents[1]
    parser.add_argument("--video_dir", type=str, default=str(_repo_root / "videos"), help="Video directory")
    parser.add_argument("--video_path_root", type=str, default=str(SCRIPT_DIR / "Path" / "Video_Path"), help="Input video path txt root directory")
    parser.add_argument("--shot_path_root", type=str, default=str(SCRIPT_DIR / "Path" / "Shot_Path"), help="Output shot txt root directory")
    parser.add_argument("--threshold", type=float, default=0.95, help="Shot boundary detection threshold (0.0~1.0)")
    parser.add_argument("--min_scene_sec", type=float, default=0.0, help="Scenes shorter than this duration (seconds) will be merged")
    parser.add_argument("--window", type=int, default=100, help="Sliding window size (frames)")
    parser.add_argument("--stride", type=int, default=50, help="Sliding window stride (frames)")
    parser.add_argument("--batch_size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--cpu", action="store_true", help="Force CPU usage")
    args = parser.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    process_to_shot_path(
        video_dir=args.video_dir,
        video_path_root=args.video_path_root,
        shot_path_root=args.shot_path_root,
        threshold=args.threshold,
        min_scene_sec=args.min_scene_sec,
        window=args.window,
        stride=args.stride,
        batch_size=args.batch_size,
        device=device,
    )
