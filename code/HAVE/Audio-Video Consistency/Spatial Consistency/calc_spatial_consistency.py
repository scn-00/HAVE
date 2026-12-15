#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calculate Spatial Consistency Score - End-to-end Evaluation Script
====================================================================
Filename: calc_spatial_consistency.py
Description:
    This script evaluates dynamic spatial relationships between "visual foreground targets" and
    "acoustic environment" in videos. By calculating "Direction Agreement" between physical proximity
    of sound-producing objects (or moving subjects) in the frame (visual distance proxy) and
    corresponding audio intensity (loudness) in instantaneous change trends, it quantifies
    synchronization performance of audio-visual modalities in spatial depth dimension.

Core Processing Pipeline (Methodology Pipeline)
--------------------------------------------------------------------
1. Visual Modality Processing (Visual Pipeline - YOLO + ByteTrack)
   - Performs per-frame object detection and tracking on input video to obtain BBox trajectories of all targets.
   - [Multi-track Fusion]: Abandons single primary target, adopts "confidence and area weighted" strategy.
     Uses target's area ratio (area ratio, s_i) and confidence (conf, c_i) as weights (w_i = s_i * c_i)
     to calculate weighted aggregated area s_scene(t) reflecting full-scene depth dynamics.
   - [Nonlinear Mapping]: To simulate human nonlinear perception of spatial depth, applies logarithmic
     transformation to s_scene(t): v(t) = ln(s_scene(t) + epsilon).

2. Audio Modality Processing (Audio Pipeline - LUFS)
   - Temporarily extracts entire audio segment from video to a temporary wav file, releases after processing
     (no longer persists).
   - Uses sliding window to calculate short-term integrated loudness A(t) (Short-term Integrated Loudness, LUFS).
   - Interpolates generated audio loudness time series to align with video's discrete frame timestamps.

3. Smoothing & Differentiation
   - [Denoising Smoothing]: Uses Exponential Moving Average (EMA, alpha=0.2) to high-frequency filter
     v(t) and A(t), obtaining v_s(t) and A_s(t).
   - [Instantaneous Trends]: Calculates first-order discrete differences (Δv(t) and ΔA(t)) to capture
     instantaneous change trajectories of audio-visual signals.

4. Dynamic Deadzone & Consistency Scoring (Deadzone & Scoring)
   - [Adaptive Deadzone]: Uses Median Absolute Deviation (MAD) to adaptively estimate noise thresholds
     (tau_v, tau_a). If change magnitude below threshold, treated as static jitter (state set to 0),
     effectively filtering minor fluctuations.
   - [Scoring Calculation (S_spatial)]: Only on "valid frames" where both visual and audio modalities
     have significant changes (non-zero derivatives), calculates proportion of frames where change
     direction (approaching/increasing vs receding/decreasing) is the same.
   - [Supplementary Diagnosis]: Calculates Spearman monotonic correlation coefficient between difference
     sequences as supplementary reference metric.

I/O Specifications
--------------------------------------------------------------------
- Input: A folder containing multiple .txt files (each txt has one video path per line).
- Output: For each input txt, generates score_<txt_stem>.txt in Score/ directory,
  CSV format (reference calc_multi_shot_consistency.py output style), with overall average line appended.

Dependencies
--------------------------------------------------------------------
- Python: ultralytics (YOLO), opencv-python, numpy, scipy, soundfile, pyloudnorm, tqdm
- System: ffmpeg (must be available in system environment variables for audio extraction)
====================================================================
"""

import os
import re
import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np
import cv2
from tqdm import tqdm

import soundfile as sf
import pyloudnorm as pyln
from scipy.stats import spearmanr

import ffmpeg

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HAVE.download_load_model import load_yolo_from_dir

# =====================================================
# 1) Load model globally: Load once, reuse thereafter
# =====================================================
YOLO_MODEL = load_yolo_from_dir()

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

# -----------------------------
# Global parameters (can be changed to CLI if needed)
# -----------------------------
USE_LOG_AREA = True
EPS = 1e-6

EMA_ALPHA_BBOX = 0.2
EMA_ALPHA_LUFS = 0.2

THRESH_BBOX_DELTA = None
THRESH_LUFS_DELTA = None

LUFS_WINDOW_SEC = 0.400
LUFS_HOP_SEC = 1.0 / 25.0

# track related
MIN_TRACK_FRAMES = 15
CONF_MIN = 0.25
TRACK_IOU = 0.5
TRACKER_CFG = "bytetrack.yaml"

# Fusion weights: w = conf^a * (area_ratio)^b
FUSE_W_CONF_POW = 1.0
FUSE_W_AREA_POW = 1.0


# =====================================================
# Utils
# =====================================================
def _safe_stem(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s


def get_video_meta(video_path: str) -> Tuple[float, int, int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return float(fps), total, w, h


def mean_ignore_nan(xs: List[float]):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if len(xs) == 0:
        return None
    return float(np.mean(xs))


# =====================================================
# Audio extraction (full video -> wav, temporary file, delete after processing)
# =====================================================
def extract_full_audio_to_wav(video_path: str, wav_path: str, sr: int = 48000):
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    (
        ffmpeg
        .input(video_path)
        .output(wav_path, ac=1, ar=sr, format="wav", loglevel="error")
        .overwrite_output()
        .run()
    )


# =====================================================
# EMA / LUFS
# =====================================================
def ema_smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    if len(x) == 0:
        return x
    y = np.zeros_like(x, dtype=np.float64)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]
    return y


def compute_lufs_short_term(wav_path: str, window_sec: float, hop_sec: float) -> Tuple[np.ndarray, np.ndarray]:
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    meter = pyln.Meter(sr)

    win = max(int(round(window_sec * sr)), 1)
    hop = max(int(round(hop_sec * sr)), 1)

    if len(audio) < win:
        l = meter.integrated_loudness(audio.astype(np.float64))
        return np.array([0.0], dtype=np.float64), np.array([l], dtype=np.float64)

    lufs_vals, times = [], []
    for start in range(0, len(audio) - win + 1, hop):
        seg = audio[start:start + win].astype(np.float64)
        l = meter.integrated_loudness(seg)
        center_time = (start + win / 2) / sr
        lufs_vals.append(l)
        times.append(center_time)

    return np.array(times, dtype=np.float64), np.array(lufs_vals, dtype=np.float64)


def interpolate_to_frame_times(src_times: np.ndarray, src_vals: np.ndarray, frame_times: np.ndarray) -> np.ndarray:
    if len(src_times) == 1:
        return np.full_like(frame_times, src_vals[0], dtype=np.float64)
    return np.interp(frame_times, src_times, src_vals, left=src_vals[0], right=src_vals[-1]).astype(np.float64)


# =====================================================
# Deadzone + DA + Spearman
# =====================================================
def sign_with_deadzone(d: np.ndarray, thr: float) -> np.ndarray:
    out = np.zeros_like(d, dtype=np.int8)
    out[d > thr] = 1
    out[d < -thr] = -1
    return out


def estimate_deadzone_threshold(d: np.ndarray, scale: float = 0.75) -> float:
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return 0.0
    med = np.median(d)
    mad = np.median(np.abs(d - med)) + 1e-12
    return float(scale * mad)


def direction_agreement_rate(delta_v: np.ndarray, delta_a: np.ndarray,
                             thr_v: float, thr_a: float) -> Tuple[float, int, int]:
    sv = sign_with_deadzone(delta_v, thr_v)
    sa = sign_with_deadzone(delta_a, thr_a)
    valid = (sv != 0) & (sa != 0)
    valid_count = int(np.sum(valid))
    if valid_count == 0:
        return float("nan"), 0, 0
    agree = (sv[valid] == sa[valid])
    agree_count = int(np.sum(agree))
    return agree_count / valid_count, agree_count, valid_count


def compute_spearman_on_deltas(dv: np.ndarray, dA: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(dv) & np.isfinite(dA)
    x, y = dv[mask], dA[mask]
    n = int(len(x))
    if n < 3:
        return {"spearman_rho": float("nan"), "spearman_p": float("nan"), "spearman_n": n}
    rho, p = spearmanr(x, y)
    return {"spearman_rho": float(rho), "spearman_p": float(p), "spearman_n": n}


# =====================================================
# YOLO Track Wrapper
# =====================================================
class YoloTrackerWrapper:
    def __init__(self, yolo_model):
        self.yolo = yolo_model

    def track_one_frame(self, frame_bgr, conf=0.25, iou=0.5, tracker="bytetrack.yaml"):
        if hasattr(self.yolo, "track"):
            res = self.yolo.track(
                source=frame_bgr,
                persist=True,
                stream=False,
                conf=conf,
                iou=iou,
                tracker=tracker,
                verbose=False
            )
            return res[0]
        raise RuntimeError("YOLO model lacks track interface, please check if load_yolo_from_dir() returns ultralytics YOLO object")


# =====================================================
# Tracking data
# =====================================================
def track_with_yolo(video_path: str, yolo_tracker: YoloTrackerWrapper) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps, total, width, height = get_video_meta(video_path)

    frames = []
    frame_idx = 0

    pbar = tqdm(total=total, desc=f"Tracking: {Path(video_path).name}", leave=False)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t = frame_idx / fps

        r0 = yolo_tracker.track_one_frame(
            frame,
            conf=CONF_MIN,
            iou=TRACK_IOU,
            tracker=TRACKER_CFG
        )

        dets = []
        boxes = getattr(r0, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            ids = getattr(boxes, "id", None)
            clss = boxes.cls
            confs = boxes.conf
            xywh = boxes.xywh

            for i in range(len(boxes)):
                tid = int(ids[i].item()) if ids is not None and ids[i] is not None else -1
                if tid < 0:
                    continue
                cls_i = int(clss[i].item())
                conf_i = float(confs[i].item())
                x, y, w, h = [float(v.item()) for v in xywh[i]]
                dets.append({"track_id": tid, "cls": cls_i, "conf": conf_i, "xywh": [x, y, w, h]})

        frames.append({"t": float(t), "detections": dets})
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    return {"fps": float(fps), "width": int(width), "height": int(height), "frames": frames}


def build_track_series(track_data: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Aggregate each track's time series: times/area_ratio/conf/cls"""
    W, H = track_data["width"], track_data["height"]
    per_tid = {}

    for fr in track_data["frames"]:
        t = fr["t"]
        for d in fr["detections"]:
            tid = d["track_id"]
            x, y, w, h = d["xywh"]
            s = (w * h) / (W * H + 1e-12)
            per_tid.setdefault(tid, {"times": [], "area_ratio": [], "conf": [], "cls_list": []})
            per_tid[tid]["times"].append(t)
            per_tid[tid]["area_ratio"].append(s)
            per_tid[tid]["conf"].append(d["conf"])
            per_tid[tid]["cls_list"].append(d["cls"])

    tracks = {}
    for tid, obj in per_tid.items():
        times = np.array(obj["times"], dtype=np.float64)
        area_ratio = np.array(obj["area_ratio"], dtype=np.float64)
        conf = np.array(obj["conf"], dtype=np.float64)
        if len(times) < MIN_TRACK_FRAMES:
            continue
        idx = np.argsort(times)
        times, area_ratio, conf = times[idx], area_ratio[idx], conf[idx]
        cls_vals = np.array(obj["cls_list"], dtype=np.int64)[idx]
        cls = int(np.bincount(cls_vals).argmax()) if len(cls_vals) else -1
        tracks[int(tid)] = {"times": times, "area_ratio": area_ratio, "conf": conf, "cls": cls}

    return tracks


def resample_track_to_frames_with_nan(track: Dict[str, Any], frame_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolate track's area_ratio/conf to each frame time.
    Set left/right to NaN, indicating frames where track does not exist.
    """
    tt = track["times"]
    ss = track["area_ratio"]
    cc = track["conf"]

    if len(tt) < 2:
        s_out = np.full_like(frame_times, np.nan, dtype=np.float64)
        c_out = np.full_like(frame_times, np.nan, dtype=np.float64)
        j = int(np.argmin(np.abs(frame_times - tt[0])))
        s_out[j] = ss[0]
        c_out[j] = cc[0]
        return s_out, c_out

    s_out = np.interp(frame_times, tt, ss, left=np.nan, right=np.nan).astype(np.float64)
    c_out = np.interp(frame_times, tt, cc, left=np.nan, right=np.nan).astype(np.float64)
    return s_out, c_out


# =====================================================
# Scheme 1: Fuse multiple tracks into s_scene(t)
# =====================================================
def fuse_tracks_to_scene_series(tracks: Dict[int, Dict[str, Any]], frame_times: np.ndarray) -> Dict[str, Any]:
    if not tracks:
        return {
            "s_scene": np.full_like(frame_times, np.nan, dtype=np.float64),
            "per_frame_num_tracks": np.zeros_like(frame_times, dtype=np.int32),
            "num_tracks_used": 0
        }

    s_list = []
    w_list = []
    for _, tr in tracks.items():
        s_on, c_on = resample_track_to_frames_with_nan(tr, frame_times)
        w_on = (np.maximum(c_on, 0.0) ** FUSE_W_CONF_POW) * (np.maximum(s_on, 0.0) ** FUSE_W_AREA_POW)
        w_on[~np.isfinite(s_on)] = np.nan
        w_on[~np.isfinite(c_on)] = np.nan
        s_list.append(s_on)
        w_list.append(w_on)

    S = np.stack(s_list, axis=0)  # (N,T)
    W = np.stack(w_list, axis=0)  # (N,T)

    valid = np.isfinite(S) & np.isfinite(W) & (W > 0)
    W2 = np.where(valid, W, 0.0)
    S2 = np.where(valid, S, 0.0)

    wsum = np.sum(W2, axis=0)
    ssum = np.sum(W2 * S2, axis=0)
    s_scene = np.full_like(wsum, np.nan, dtype=np.float64)
    ok = wsum > 0
    s_scene[ok] = ssum[ok] / wsum[ok]

    per_frame_num_tracks = np.sum(valid, axis=0).astype(np.int32)
    num_tracks_used = int(S.shape[0])

    return {
        "s_scene": s_scene.astype(np.float64),
        "per_frame_num_tracks": per_frame_num_tracks,
        "num_tracks_used": num_tracks_used
    }


# =====================================================
# Score computation
# =====================================================
def compute_score_scene(s_scene_on_frames: np.ndarray, lufs_on_frames: np.ndarray) -> Dict[str, Any]:
    valid = np.isfinite(s_scene_on_frames) & np.isfinite(lufs_on_frames)
    if np.sum(valid) < MIN_TRACK_FRAMES:
        return {
            "score": float("nan"),
            "agree": 0, "valid": 0,
            "thr_bbox": None, "thr_lufs": None,
            "spearman_rho": float("nan"), "spearman_p": float("nan"), "spearman_n": 0
        }

    s = s_scene_on_frames.copy()
    A = lufs_on_frames.copy()

    v = np.log(s + EPS) if USE_LOG_AREA else s

    v_s = ema_smooth(np.where(np.isfinite(v), v, 0.0), EMA_ALPHA_BBOX)
    A_s = ema_smooth(np.where(np.isfinite(A), A, 0.0), EMA_ALPHA_LUFS)

    dv = np.diff(v_s, prepend=np.nan)
    dA = np.diff(A_s, prepend=np.nan)

    valid_delta = valid & np.roll(valid, 1)
    valid_delta[0] = False

    dv2 = dv[valid_delta]
    dA2 = dA[valid_delta]
    if len(dv2) == 0:
        return {
            "score": float("nan"),
            "agree": 0, "valid": 0,
            "thr_bbox": None, "thr_lufs": None,
            "spearman_rho": float("nan"), "spearman_p": float("nan"), "spearman_n": 0
        }

    sp = compute_spearman_on_deltas(dv2, dA2)

    thr_v = THRESH_BBOX_DELTA if THRESH_BBOX_DELTA is not None else estimate_deadzone_threshold(dv2)
    thr_a = THRESH_LUFS_DELTA if THRESH_LUFS_DELTA is not None else estimate_deadzone_threshold(dA2)

    da, agree, vcount = direction_agreement_rate(dv2, dA2, thr_v, thr_a)

    return {
        "score": float(da),
        "agree": int(agree),
        "valid": int(vcount),
        "thr_bbox": float(thr_v),
        "thr_lufs": float(thr_a),
        **sp
    }


# =====================================================
# One video (audio uses temporary wav, release after processing)
# =====================================================
def spatial_consistency_one_video(video_path: str, audio_sr: int = 48000) -> Dict[str, Any]:
    # Use a temporary directory to hold this video's wav, automatically cleaned up when with block exits (no files left)
    with tempfile.TemporaryDirectory(prefix="spatial_wav_") as tmpdir:
        wav_path = str(Path(tmpdir) / "audio.wav")
        extract_full_audio_to_wav(video_path, wav_path, sr=audio_sr)

        yolo_tracker = YoloTrackerWrapper(YOLO_MODEL)
        track_data = track_with_yolo(video_path, yolo_tracker=yolo_tracker)

        fps = track_data["fps"]
        frame_times = np.array([fr["t"] for fr in track_data["frames"]], dtype=np.float64)

        tracks = build_track_series(track_data)
        if not tracks:
            return {"video_path": video_path, "error": "No valid track found (possibly no detection or track too short)"}

        fused = fuse_tracks_to_scene_series(tracks, frame_times)
        s_scene = fused["s_scene"]

        lufs_t, lufs = compute_lufs_short_term(wav_path, LUFS_WINDOW_SEC, LUFS_HOP_SEC)
        lufs_on_frames = interpolate_to_frame_times(lufs_t, lufs, frame_times)

        score_info = compute_score_scene(s_scene, lufs_on_frames)

        return {
            "video_path": video_path,
            "fps": float(fps),

            "num_tracks_used": int(fused["num_tracks_used"]),
            "avg_tracks_per_frame": float(np.mean(fused["per_frame_num_tracks"])),

            "score": score_info["score"],
            "agree_frames": score_info["agree"],
            "valid_frames": score_info["valid"],

            "spearman_rho_delta": score_info["spearman_rho"],
            "spearman_p_delta": score_info["spearman_p"],
            "spearman_n_delta": score_info["spearman_n"],

            "thr_bbox_delta": score_info["thr_bbox"],
            "thr_lufs_delta": score_info["thr_lufs"],
        }


# =====================================================
# CLI
# =====================================================
def parse_args():
    p = argparse.ArgumentParser()
    # Video list txt folder (each txt contains one video path per line)
    p.add_argument(
        "--txt_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "Path" / "Video_Path" / "Spatial Consistency"),
        help="Directory containing video list txt files (each txt has one video path per line)"
    )
    # Output directory: generate score_<txt_stem>.txt for each input txt in this directory
    p.add_argument(
        "--out_dir",
        type=str,
        default="Score",
        help="Output directory for score_xxx.txt, relative paths based on script directory"
    )
    p.add_argument("--audio_sr", type=int, default=48000, help="Sample rate for extracting temporary wav")
    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = list(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for txt_file in sorted(txt_files):
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = ["video,score,agree_frames,valid_frames,spearman_rho,num_tracks_used,fps,video_path"]
        scores = []

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            try:
                res = spatial_consistency_one_video(str(vp), audio_sr=args.audio_sr)

                if "error" in res:
                    lines.append(
                        f"{vp.stem},,,,,,,{str(vp)} ERROR: {res['error'].replace(',', ';')}"
                    )
                    continue

                score = res.get("score", None)
                valid_frames = res.get("valid_frames", 0)
                agree_frames = res.get("agree_frames", 0)
                rho = res.get("spearman_rho_delta", float("nan"))
                num_tracks = res.get("num_tracks_used", 0)
                fps = res.get("fps", 0.0)

                if score is None or (not np.isfinite(score)) or valid_frames == 0:
                    lines.append(
                        f"{vp.stem},,,"
                        f"{int(valid_frames)},,"
                        f"{int(num_tracks)},"
                        f"{fps:.3f},"
                        f"{str(vp)}"
                    )
                else:
                    rho_str = f"{rho:.6f}" if (rho is not None and np.isfinite(rho)) else ""
                    lines.append(
                        f"{vp.stem},"
                        f"{float(score):.6f},"
                        f"{int(agree_frames)},"
                        f"{int(valid_frames)},"
                        f"{rho_str},"
                        f"{int(num_tracks)},"
                        f"{fps:.3f},"
                        f"{str(vp)}"
                    )
                    scores.append(float(score))

            except Exception as e:
                lines.append(
                    f"{vp.stem},,,,,,,"
                    f"{str(vp)} ERROR: {str(e).replace(',', ';')}"
                )

        lines.append("")
        avg = mean_ignore_nan(scores)
        lines.append(
            f"ALL_VIDEOS_AVG_SCORE = {avg:.6f} (n={len(scores)})"
            if avg is not None else
            "ALL_VIDEOS_AVG_SCORE = none"
        )

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {str(score_txt_path)}\n")


if __name__ == "__main__":
    main()
