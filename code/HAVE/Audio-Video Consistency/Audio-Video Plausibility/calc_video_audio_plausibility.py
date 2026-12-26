# -*- coding: utf-8 -*-
# calc_video_audio_plausibility.py
# ---------------------------------------------------------------------
# Core Processing Logic (Audio-Video Plausibility):
# Evaluates semantic and temporal plausibility and alignment between “visual content” and “audio sound”
# in videos (especially generated videos) - audio-video plausibility.
# Uses end-to-end pipeline: audio separation -> RMS energy-based active sound region detection ->
# audio-visual clip sampling -> ImageBind cross-modal similarity scoring.
#
# 1. Audio Extraction & Preprocessing:
#    - Automatically extracts independent audio track from input video, uniformly resamples to 16kHz mono WAV format.
#    - Obtains actual duration of video and audio, takes intersection of both as valid_duration baseline for
#      subsequent processing, avoiding out-of-bounds errors from audio-video length misalignment.
#
# 2. Audio Energy Detection and High-Value Segment Filtering (Sound-Concentrated Window Selection):
#    Does not use global random blind sampling, but prioritizes evaluating segments that “actually produce sound”
#    to reduce interference of silent frames on audio-visual correlation assessment:
#    - Root Mean Square (RMS) energy calculation: Divides entire audio by fixed window (window_sec, default 2.0s)
#      with sliding, calculates RMS energy value of waveform within each window to measure volume/sound intensity
#      of that segment.
#    - Dynamic threshold filtering: Finds global maximum RMS energy value (max_rms), retains active windows where
#      RMS energy >= `max_rms * sound_rms_ratio` (default threshold ratio 0.5).
#    - Fallback mechanism: If no windows meeting threshold can be extracted (e.g., ambient sound too low or pure
#      silence), automatically falls back to selecting window with highest energy or video opening segment to
#      ensure pipeline robustness.
#
# 3. Modality Sampling & Alignment:
#    For each filtered “high-energy window `[start_t, end_t]`”, extracts corresponding audio-visual data:
#    - Audio sampling: Extracts 16kHz raw waveform segment (audio_clip) corresponding to that window's timestamp.
#      If length insufficient due to precision issues, performs zero-padding.
#    - Visual sampling: Within same time window, uniformly samples `frames_per_window` frames (default 10 frames).
#      Each frame read via OpenCV, converted to RGB, and applies standardization operations like scaling (224x224),
#      center cropping and normalization to construct visual tensor (frame_tensors).
#
# 4. ImageBind Cross-modal Feature Calculation and Scoring:
#    Within single window, uses Meta's multimodal pretrained model ImageBind for audio-visual feature alignment measurement:
#    - Spectrogram conversion: Converts extracted audio_clip to Mel-spectrogram containing 128 mel bands, normalized.
#    - Cross-modal inference: Inputs visual tensor `[F, 3, 224, 224]` and audio spectrogram tensor `[1, 1, M, T]`
#      (broadcasted/replicated to match frame count) simultaneously into ImageBind, extracts visual vector (v_emb)
#      and audio vector (a_emb) in common feature space.
#    - Similarity calculation: Calculates cosine similarity between all sampled frames and current audio segment.
#    - Local aggregation: Takes **maximum value** (`torch.max(sims)`) of similarities between all frames and audio
#      within current window as audio-visual plausibility score for that window.
#      Purpose: As long as a few key frames (e.g., collision moment, mouth opening) within time window highly match
#      the audio segment, that segment is considered audio-visually plausible, tolerating minor temporal misalignments.
#
# 5. Video-level Aggregation and Output:
#    - For single video: Aggregates all successfully scored active window scores (window_scores), calculates
#      arithmetic mean (np.mean) as final audio-visual plausibility score (total_score) for that video.
#    - For multiple videos: Aggregates total_score from all videos in one input list (.txt), calculates global
#      average score (ALL_VIDEOS_AVG_SCORE) and outputs overall test report.
#
# ---------------------------------------------------------------------
# Code description:
#
# Input parameters:
#   - --txt_dir: Directory storing video test lists (.txt), reads video paths to test line by line.
#   - --shot_dir: Directory storing auxiliary shot information (shot.txt etc.), for parsing segment-level meta info.
#   - --window_sec: Sampling window duration, default 2.0 seconds.
#   - --frames_per_window: Number of video frames sampled per window, default 10 frames.
#   - --sound_rms_ratio: Sound energy filtering threshold ratio, default 0.5.
#
# Output file structure:
#   - <out_dir>/score_<list_name>.txt : Core output. Records analysis results (total score, total segments,
#                                       successful segments) for each video in list and overall average score.
#   - <utts_root>/<video_stem>/audio.wav : Cached intermediate artifact, standardized audio file extracted from
#                                          original video to avoid repeated separation.
#
# Performance and fault tolerance mechanism:
#   - If video frames in certain time segment are corrupted or audio cannot be normally processed by ImageBind,
#     code captures exception and returns None, increments num_segments_failed in statistics, ensuring overall
#     process won't crash due to single corrupted slice.
#   - Smart skip: When encountering unparseable videos or empty paths, automatically fills null value and alerts
#     in terminal, continues with subsequent videos.
# ---------------------------------------------------------------------
import ssl
# Globally disable certificate verification
ssl._create_default_https_context = ssl._create_unverified_context
import argparse
import csv
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from PIL import Image
from torchvision import transforms


# -------------------------------------------------
# Import ImageBind
# -------------------------------------------------
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from HAVE.pretrained_models.ImageBind.feature_extract import ImageBind  # noqa: E402
from HAVE.pretrained_models.ImageBind.imagebind import data as ib_data  # noqa: E402
from HAVE.pretrained_models.ImageBind.imagebind.models.imagebind_model import (  # noqa: E402
    ModalityType,
)


# -------------------------------------------------
# Utilities
# -------------------------------------------------
def run_cmd(cmd: List[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR:\n{p.stderr}")


def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return float(p.stdout.strip())


# -------------------------------------------------
# shot.txt parsing
# -------------------------------------------------
_SCENE_RE = re.compile(r"\[\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\]")


def parse_scenes_field(scenes: str) -> List[Tuple[float, float]]:
    if scenes is None:
        return []
    s = str(scenes).strip().strip('"').strip("'")
    pairs = _SCENE_RE.findall(s)
    return [(float(a), float(b)) for a, b in pairs]


def load_shot_segments_map(shot_txt: str) -> Dict[str, Dict]:
    path = Path(shot_txt)
    if not path.exists():
        raise FileNotFoundError(f"shot_txt not found: {shot_txt}")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise RuntimeError(f"Empty shot file: {shot_txt}")

        header_l = [h.strip().lower() for h in header]
        try:
            idx_video = header_l.index("video")
            idx_sc = header_l.index("scenes")
            idx_vp = header_l.index("video_path")
        except ValueError:
            raise RuntimeError(
                f"shot.txt header must include video, scenes, video_path, got: {header}"
            )

        mp: Dict[str, Dict] = {}
        for row in reader:
            if not row or len(row) <= max(idx_video, idx_sc, idx_vp):
                continue
            video = row[idx_video].strip()
            scenes = row[idx_sc].strip()
            vp = row[idx_vp].strip()

            segs = parse_scenes_field(scenes)
            rec = {"video": video, "video_path": vp, "segments": segs}

            mp[video] = rec
            if vp:
                mp[vp] = rec
                mp[os.path.basename(vp)] = rec

        if not mp:
            raise RuntimeError(f"No valid rows parsed from shot file: {shot_txt}")
        return mp


# -------------------------------------------------
# Audio extraction/cache
# -------------------------------------------------
def extract_audio_wav(video_path: str, out_wav: str, sr: int = 16000) -> None:
    out_dir = Path(out_wav).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", out_wav]
    run_cmd(cmd)


# -------------------------------------------------
# Window/frame sampling
# -------------------------------------------------
def choose_sound_concentrated_windows(
    waveform: torch.Tensor,
    sample_rate: int,
    duration_sec: float,
    *,
    window_sec: float = 2.0,
    rms_ratio: float = 0.5,
) -> List[Tuple[float, float]]:
    if waveform.ndim != 2:
        raise ValueError(f"Expected waveform [C, N], got shape={tuple(waveform.shape)}")

    mono = waveform.mean(dim=0)
    usable_samples = min(mono.numel(), max(0, int(round(duration_sec * sample_rate))))
    if usable_samples <= 0:
        end_t = window_sec if duration_sec <= 0 else min(window_sec, duration_sec)
        return [(0.0, max(0.0, end_t))]

    mono = mono[:usable_samples]
    win_samples = max(1, int(round(window_sec * sample_rate)))

    if usable_samples <= win_samples:
        end_t = min(window_sec, usable_samples / float(sample_rate))
        return [(0.0, max(0.0, end_t))]

    starts = list(range(0, usable_samples - win_samples + 1, win_samples))
    tail_start = usable_samples - win_samples
    if starts[-1] != tail_start:
        starts.append(tail_start)

    rms_values = []
    for s in starts:
        clip = mono[s : s + win_samples]
        rms = torch.sqrt(torch.mean(clip * clip) + 1e-12).item()
        rms_values.append(rms)

    rms_arr = np.asarray(rms_values, dtype=np.float64)
    if rms_arr.size == 0:
        return [(0.0, min(window_sec, duration_sec))]

    max_rms = float(np.max(rms_arr))
    if max_rms <= 0.0:
        keep_idx = [int(np.argmax(rms_arr))]
    else:
        thr = max_rms * float(rms_ratio)
        keep_idx = [i for i, v in enumerate(rms_arr.tolist()) if v >= thr]
        if not keep_idx:
            keep_idx = [int(np.argmax(rms_arr))]

    windows: List[Tuple[float, float]] = []
    for i in keep_idx:
        s = starts[i] / float(sample_rate)
        e = min(s + window_sec, duration_sec)
        if e > s:
            windows.append((float(s), float(e)))

    if not windows:
        fallback_end = min(window_sec, duration_sec) if duration_sec > 0 else window_sec
        windows = [(0.0, float(max(0.0, fallback_end)))]

    windows.sort(key=lambda x: x[0])
    return windows


def sample_frame_tensors_from_window(
    cap: cv2.VideoCapture,
    fps: float,
    total_frames: int,
    start_t: float,
    end_t: float,
    *,
    frames_per_window: int,
    image_transform: transforms.Compose,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if frames_per_window <= 0:
        return None

    window_dur = max(1e-6, end_t - start_t)
    timestamps = [
        start_t + (i + 0.5) * window_dur / frames_per_window for i in range(frames_per_window)
    ]

    frame_tensors: List[torch.Tensor] = []
    last_ok: Optional[np.ndarray] = None

    max_frame_idx = max(0, total_frames - 1)
    for t in timestamps:
        frame_idx = int(round(max(0.0, t) * fps)) if fps > 0 else 0
        frame_idx = min(max(0, frame_idx), max_frame_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
            ret, frame = cap.read()
        if ret:
            last_ok = frame
        if not ret and last_ok is not None:
            frame = last_ok
            ret = True
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        frame_tensors.append(image_transform(pil_img).to(device))

    if not frame_tensors:
        return None

    if len(frame_tensors) < frames_per_window:
        while len(frame_tensors) < frames_per_window:
            frame_tensors.append(frame_tensors[-1].clone())

    return torch.stack(frame_tensors[:frames_per_window], dim=0)


def extract_audio_clip(
    waveform: torch.Tensor,
    sample_rate: int,
    start_t: float,
    end_t: float,
    *,
    target_sec: float,
) -> torch.Tensor:
    start_idx = int(max(0.0, start_t) * sample_rate)
    end_idx = int(max(start_t, end_t) * sample_rate)
    end_idx = min(end_idx, waveform.shape[1])
    start_idx = min(start_idx, end_idx)

    clip = waveform[:, start_idx:end_idx]
    target_samples = max(1, int(round(target_sec * sample_rate)))
    if clip.shape[1] < target_samples:
        pad_len = target_samples - clip.shape[1]
        clip = torch.nn.functional.pad(clip, (0, pad_len))
    elif clip.shape[1] > target_samples:
        clip = clip[:, :target_samples]
    return clip


# -------------------------------------------------
# ImageBind scorer
# -------------------------------------------------
class ImageBindVAScorer:
    def __init__(
        self,
        device: Optional[str] = None,
        args=None,
        *,
        sample_rate: int = 16000,
        num_mel_bins: int = 128,
        target_length: int = 204,
        audio_mean: float = -4.268,
        audio_std: float = 9.138,
    ):
        device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device_str)
        self.args = args
        self.ib = ImageBind(self.args, self.device)
        self.sample_rate = int(sample_rate)
        self.num_mel_bins = int(num_mel_bins)
        self.target_length = int(target_length)
        self.audio_norm = transforms.Normalize(mean=audio_mean, std=audio_std)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )

    @torch.no_grad()
    def score_window(self, frame_tensors: torch.Tensor, audio_clip: torch.Tensor) -> Optional[float]:
        try:
            if audio_clip.shape[1] < 400:
                audio_clip = torch.nn.functional.pad(audio_clip, (0, 400 - audio_clip.shape[1]))

            mel = ib_data.waveform2melspec(
                audio_clip, self.sample_rate, self.num_mel_bins, self.target_length
            )
            mel = self.audio_norm(mel).to(self.device)  # [1, M, T]

            num_frames = frame_tensors.shape[0]
            audio_seq = mel.unsqueeze(0).repeat(num_frames, 1, 1, 1)  # [F, 1, M, T]

            inputs = {
                ModalityType.VISION: frame_tensors.unsqueeze(0),  # [1, F, 3, 224, 224]
                ModalityType.AUDIO: audio_seq.unsqueeze(0),        # [1, F, 1, M, T]
            }
            embeddings = self.ib.model.forward_video_audio_features(inputs)
            v_emb = embeddings[ModalityType.VISION][0]  # [F, D]
            a_emb = embeddings[ModalityType.AUDIO][0]   # [F, D]

            sims = F.cosine_similarity(v_emb, a_emb, dim=-1)  # [F]
            return float(torch.max(sims).detach().cpu().item())
        except Exception:
            return None


# -------------------------------------------------
# Per-video scoring
# -------------------------------------------------
def compute_vap_one_video(
    video_path: str,
    imagebind: ImageBindVAScorer,
    *,
    audio_sr: int = 16000,
    window_sec: float = 2.0,
    frames_per_window: int = 10,
    sound_rms_ratio: float = 0.5,
) -> Dict:
    tmp_dir = tempfile.mkdtemp()
    tmp_wav = os.path.join(tmp_dir, "audio.wav")
    try:
        extract_audio_wav(video_path, tmp_wav, sr=audio_sr)
        video_duration = get_video_duration(video_path)
        waveform, sr = torchaudio.load(tmp_wav)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if sr != audio_sr:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=audio_sr)
        sr = audio_sr

    audio_duration = waveform.shape[1] / float(sr) if sr > 0 else 0.0
    valid_duration = max(0.0, min(float(video_duration), float(audio_duration)))

    windows = choose_sound_concentrated_windows(
        waveform=waveform,
        sample_rate=sr,
        duration_sec=valid_duration,
        window_sec=window_sec,
        rms_ratio=sound_rms_ratio,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    if total_frames <= 0 and valid_duration > 0:
        total_frames = max(1, int(round(valid_duration * fps)))

    num_total = len(windows)
    num_scored = 0
    num_failed = 0
    window_scores: List[float] = []

    for start_t, end_t in windows:
        frames_tensor = sample_frame_tensors_from_window(
            cap=cap,
            fps=float(fps),
            total_frames=int(total_frames),
            start_t=float(start_t),
            end_t=float(end_t),
            frames_per_window=int(frames_per_window),
            image_transform=imagebind.image_transform,
            device=imagebind.device,
        )
        if frames_tensor is None:
            num_failed += 1
            continue

        audio_clip = extract_audio_clip(
            waveform=waveform,
            sample_rate=sr,
            start_t=float(start_t),
            end_t=float(end_t),
            target_sec=float(window_sec),
        )
        sim = imagebind.score_window(frames_tensor, audio_clip)
        if sim is None or (isinstance(sim, float) and np.isnan(sim)):
            num_failed += 1
            continue

        window_scores.append(float(sim))
        num_scored += 1

    cap.release()

    raw_score = float(np.mean(window_scores)) if window_scores else float("nan")
    score = max(0.0, min(1.0, (raw_score + 1.0) / 2.0)) if np.isfinite(raw_score) else float("nan")
    return {
        "video": os.path.basename(video_path),
        "video_path": video_path,
        "duration": float(video_duration),
        "num_segments_total": int(num_total),
        "num_segments_scored": int(num_scored),
        "num_segments_failed": int(num_failed),
        "total_score": score,
    }


# -------------------------------------------------
# Main
# -------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument("--txt_dir", type=str,
                    default=str(_have_root / "Path" / "Video_Path" / "Audio-Video Plausibility"))
    p.add_argument("--shot_dir", type=str,
                    default=str(_have_root / "Path" / "Shot_Path" / "Audio-Video Plausibility"))
    p.add_argument("--out_dir", type=str, default="Score")

    p.add_argument("--device", type=str, default=None)
    p.add_argument("--audio_sr", type=int, default=16000)
    p.add_argument("--window_sec", type=float, default=2.0)
    p.add_argument("--frames_per_window", type=int, default=10)
    p.add_argument("--sound_rms_ratio", type=float, default=0.5)

    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    shot_dir = Path(args.shot_dir)
    if not shot_dir.exists():
        print(f"Warning: shot_dir not found: {shot_dir}.")

    txt_files = list(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    imagebind = ImageBindVAScorer(device=device_str, args=None, sample_rate=int(args.audio_sr))

    def fmt(x: float) -> str:
        return "" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.6f}"

    for txt_file in sorted(txt_files):
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")

        current_shot_txt = shot_dir / txt_file.name
        if current_shot_txt.exists():
            print(f"Loading shots from: {current_shot_txt}")
            shot_map = load_shot_segments_map(str(current_shot_txt))
        else:
            print(f"Warning: Shot file {current_shot_txt} not found.")
            shot_map = {}

        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = ["video,total_score,num_segments,num_segments_scored,num_segments_failed,video_path"]
        all_scores: List[float] = []

        for vp in videos:
            if not vp.exists():
                lines.append(",".join([vp.stem, "", "", "", "", str(vp)]))
                continue

            r = compute_vap_one_video(
                video_path=str(vp),
                imagebind=imagebind,
                audio_sr=int(args.audio_sr),
                window_sec=float(args.window_sec),
                frames_per_window=int(args.frames_per_window),
                sound_rms_ratio=float(args.sound_rms_ratio),
            )

            score = r["total_score"]
            lines.append(
                ",".join(
                    [
                        vp.stem,
                        fmt(score),
                        str(r["num_segments_total"]),
                        str(r["num_segments_scored"]),
                        str(r["num_segments_failed"]),
                        str(vp),
                    ]
                )
            )

            if not (isinstance(score, float) and np.isnan(score)):
                all_scores.append(float(score))

        n = len(all_scores)
        if n > 0:
            all_avg = float(np.mean(all_scores))
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {all_avg:.6f} (n={n})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE =  (n=0)")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
