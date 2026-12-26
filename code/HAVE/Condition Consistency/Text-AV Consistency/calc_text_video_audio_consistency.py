# calc_text_video_audio_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Text-AV Consistency):
# Evaluates consistency of generated video results with prompt descriptions across three cross-modal dimensions:
#   TV — Whether video frames faithfully reproduce text-described visual content (ViCLIP)
#   TA — Whether audio contains text-described dialogue/sound effects (CLAP)
#   VA — Whether video frames and audio track are internally coordinated (ImageBind)
#
# 1. Shot segmentation:
#    Read shot boundaries pre-detected by TransNetV2 from Shot_Path, merge/align via
#    merge_boundaries_to_n_segments to exactly N segments (N = number of shots in prompt,
#    usually 2), ensuring "video segment count == text segment count".
#
# 2. IoU temporal consistency:
#    Calculate 1D IoU between prompt-specified time segments (s_i, e_i) and actual video
#    segments (ŝ_i, ê_i), measuring whether generated video transition timing matches prompt requirements.
#
# 3. TV consistency (segment-adaptive):
#    For each segment, read frames, select strategy based on segment duration:
#    - segment < 2s → sample 8 frames from entire segment, single ViCLIP calculation
#    - segment >= 2s → evenly divide into n_segments=2 sub-fragments, sample 8 frames each,
#      take top-k=1 highest similarity as segment score
#    Normalize: (cos + 1) / 2 → [0, 1]
#
# 4. TA consistency (segment-adaptive):
#    For each segment, extract audio, select strategy based on segment duration:
#    - segment < 5s → entire segment single CLAP calculation
#    - segment >= 5s → sliding window 5s/2.5s scan, take top-k=1 highest similarity
#    Normalize: (cos + 1) / 2 → [0, 1]
#
# 5. VA consistency:
#    For each segment, use ImageBind to simultaneously extract video and audio embeddings,
#    calculate cosine similarity.
#    Normalize: (cos + 1) / 2 → [0, 1]
#
# 6. Score fusion:
#    seg_score_i = IoU_i * (tv_i + ta_i + va_i) / 3
#    video_score = sum(seg_score_i * dur_i) / sum(dur_i)  (weighted by text segment duration)
#    ALL_VIDEOS_AVG_SCORE = mean_iou * (mean_tv + mean_ta + mean_va) / 3
# ---------------------------------------------------------------------
# Input:
#   --txt_dir:  Video path list directory (each .txt corresponds to one model)
#   --json_dir: Json/ directory (one JSON per model, contains video_text + audio_text + time)
#   --shot_dir: Shot_Path directory (one shot.txt per model)
#
# Output:
#   Score/score_{model}.txt
#   Format: video,total_score,avg_iou,avg_tv,avg_ta,avg_va,video_path
#   End: ALL_VIDEOS_AVG_SCORE = xxx (n=xxx)
#
# Dependencies:
#   pip install numpy torch opencv-python librosa laion_clap
#   System needs ffmpeg installed
# ---------------------------------------------------------------------

import os
import re
import csv
import json
import argparse
import tempfile
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F
import librosa
import laion_clap

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[2]))
sys.path.insert(0, str(SCRIPT_DIR.parents[1]))
from download_load_model import load_viclip_from_dir, load_laion_clap_from_dir
from pretrained_models.ImageBind.feature_extract import ImageBind


# ============================================================
# Basic utils
# ============================================================
def normalize_cos(x):
    return max(0.0, min(1.0, (x + 1.0) / 2.0))


def iou_1d(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / union) if union > 0 else 0.0


def run_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR:\n{p.stderr}")


def get_video_duration(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return float(p.stdout.strip())


@dataclass
class VideoSegment:
    start: float
    end: float


# ============================================================
# FFmpeg helpers
# ============================================================
def extract_audio_wav(video_path, out_wav, sr=48000):
    run_cmd([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", out_wav,
    ])


def cut_audio_wav(in_wav, start, end, out_wav, sr=48000):
    dur = max(0.0, end - start)
    run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
        "-i", in_wav, "-ac", "1", "-ar", str(sr), "-f", "wav", out_wav,
    ])


def cut_video_mp4_keep_audio(in_mp4, start, end, out_mp4):
    dur = max(0.1, end - start)
    run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}", "-i", in_mp4, "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", out_mp4,
    ])


def can_decode_at_least_one_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    ok, _ = cap.read()
    cap.release()
    return bool(ok)


def _read_frames_in_range(video_path, start, end):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    frames = []
    for _ in range(max(1, int(end * fps) - int(start * fps))):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _write_frames_to_video(frames, out_path, fps=30.0):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def read_all_frames(video_path):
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


# ============================================================
# Shot boundary parsing & merging
# ============================================================
_SCENE_RE = re.compile(r"\[\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\]")


def parse_scenes_field(scenes):
    if scenes is None:
        return []
    s = str(scenes).strip().strip('"').strip("'")
    return [(float(a), float(b)) for a, b in _SCENE_RE.findall(s)]


def load_shot_segments_map(shot_txt):
    path = Path(shot_txt)
    if not path.exists():
        return {}
    mp = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return {}
        hl = [h.strip().lower() for h in header]
        if "video" not in hl or "scenes" not in hl:
            return {}
        iv, isc = hl.index("video"), hl.index("scenes")
        for row in reader:
            if not row or len(row) <= max(iv, isc):
                continue
            video = row[iv].strip()
            segs = parse_scenes_field(row[isc].strip())
            if video and segs:
                mp[video] = segs
    return mp


def boundaries_from_shot_segments(segments, T):
    b = [0.0, T]
    for s, e in segments:
        if 0.0 < s < T:
            b.append(float(s))
        if 0.0 < e < T:
            b.append(float(e))
    return sorted(set(b))


def merge_boundaries_to_n_segments(boundaries, T, n):
    if n <= 0:
        return []
    b = sorted(set([0.0] + [x for x in boundaries if 0.0 < x < T] + [T]))
    if len(b) < n + 1:
        cuts = [i * T / n for i in range(n + 1)]
        return [VideoSegment(cuts[i], cuts[i + 1]) for i in range(n)]
    candidates = b[1:-1]
    target = [i * T / n for i in range(1, n)]
    chosen, used = [], set()
    for t in target:
        idx = int(np.argmin([abs(c - t) if j not in used else 1e9
                             for j, c in enumerate(candidates)]))
        used.add(idx)
        chosen.append(candidates[idx])
    chosen = sorted(chosen)
    final = [0.0] + chosen + [T]
    return [VideoSegment(final[i], final[i + 1]) for i in range(n)]


# ============================================================
# ViCLIP helpers
# ============================================================
V_MEAN = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
V_STD = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)


def _normalize_img(data):
    return (data / 255.0 - V_MEAN) / V_STD


def _pool_feat_to_2d(x):
    if x.dim() == 2:
        return x
    if x.dim() == 3:
        return x.mean(dim=1)
    if x.dim() == 1:
        return x.unsqueeze(0)
    raise ValueError(f"Unsupported feat shape: {tuple(x.shape)}")


def frames2tensor(frames_bgr, fnum=8, target_size=(224, 224), device=torch.device("cpu")):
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


def segment_indices(total_frames, n_segments, fnum):
    if total_frames <= 0:
        return []
    segs = []
    for s in range(n_segments):
        start = int(total_frames * s / n_segments)
        end = max(start, int(total_frames * (s + 1) / n_segments) - 1)
        segs.append(np.linspace(start, end, fnum).astype(int))
    return segs


# ============================================================
# CLAP helpers
# ============================================================
def _l2_normalize(x, dim=-1, eps=1e-12):
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))


def int16_to_float32(x):
    return (x / 32767.0).astype(np.float32)


def float32_to_int16(x):
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def sliding_window_segments(audio_data, sample_rate, window_sec, hop_sec):
    ws = int(window_sec * sample_rate)
    hs = int(hop_sec * sample_rate)
    total = len(audio_data)
    if total <= ws:
        return [audio_data]
    segs, start = [], 0
    while start < total:
        end = min(start + ws, total)
        segs.append(audio_data[start:end])
        start += hs
        if end >= total:
            break
    return segs


# ============================================================
# Model wrappers
# ============================================================
class ViCLIPScorer:
    def __init__(self, device, fnum=8, size=224):
        self.device = torch.device(device)
        self.fnum = fnum
        self.size = size
        self.clip, self.tokenizer = load_viclip_from_dir()
        self.clip = self.clip.to(self.device).eval()
        self._tc = {}

    @torch.no_grad()
    def _cosine(self, frames_bgr, text):
        vt = frames2tensor(frames_bgr, fnum=self.fnum,
                           target_size=(self.size, self.size), device=self.device)
        vf = F.normalize(_pool_feat_to_2d(self.clip.get_vid_features(vt)), dim=-1)
        if text not in self._tc:
            self.clip.get_text_features(text, self.tokenizer, self._tc)
        tf = F.normalize(_pool_feat_to_2d(self._tc[text]), dim=-1)
        return float((vf @ tf.t())[0, 0].cpu().item())

    def score(self, frames_bgr, text, n_segments=2, topk=1, seg_dur=0.0):
        if not text or not frames_bgr:
            return 0.0
        if seg_dur >= 2.0 and len(frames_bgr) >= n_segments * self.fnum:
            sims = []
            for idx in segment_indices(len(frames_bgr), n_segments, self.fnum):
                sf = [frames_bgr[i] for i in idx if i < len(frames_bgr)]
                if sf:
                    sims.append(self._cosine(sf, text))
            if sims:
                return float(np.mean(sorted(sims, reverse=True)[:topk]))
        return self._cosine(frames_bgr, text)


class CLAPScorer:
    def __init__(self, device, audio_sr=48000):
        self.device = torch.device(device)
        self.audio_sr = audio_sr
        self.model = load_laion_clap_from_dir()

    @torch.no_grad()
    def _cosine(self, audio_data, text):
        aq = int16_to_float32(float32_to_int16(audio_data.reshape(1, -1)))
        at = torch.from_numpy(aq).float().to(self.device)
        ae = _l2_normalize(
            self.model.get_audio_embedding_from_data(x=at, use_tensor=True), dim=-1)
        te = _l2_normalize(
            self.model.get_text_embedding([text], use_tensor=True), dim=-1)
        return float((ae * te).sum(dim=-1).item())

    def score(self, wav_path, text, window_sec=5.0, hop_sec=2.5, topk=1, seg_dur=0.0):
        if not text:
            return 0.0
        audio_data, _ = librosa.load(wav_path, sr=self.audio_sr, mono=True)
        if seg_dur >= window_sec:
            chunks = sliding_window_segments(audio_data, self.audio_sr, window_sec, hop_sec)
            sims = [self._cosine(c, text) for c in chunks]
            if sims:
                return float(np.mean(sorted(sims, reverse=True)[:topk]))
        return self._cosine(audio_data, text)


class ImageBindVAScorer:
    def __init__(self, device):
        self.device = torch.device(device)
        self.ib = ImageBind(None, self.device)

    @torch.no_grad()
    def score(self, seg_video_path):
        try:
            v_emb, a_emb = self.ib.get_video_audio_embedding([seg_video_path])
            sim = self.ib.compute_diff_similarity(v_emb, a_emb)
            if torch.is_tensor(sim):
                return float(sim[0].cpu().item())
            if isinstance(sim, (list, tuple, np.ndarray)):
                return float(sim[0])
            return float(sim)
        except Exception as e:
            print(f"[warn] ImageBind VA failed for {seg_video_path}: {e}")
            return None


# ============================================================
# Data loading
# ============================================================
def load_text_data(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["video_file"]: item for item in data}


# ============================================================
# Evaluate one video
# ============================================================
def evaluate_one_video(
    video_path, text_entry, shot_map,
    viclip, clap, imagebind,
    audio_sr=48000, n_segments=2, tv_topk=1,
    window_sec=5.0, hop_sec=2.5, ta_topk=1,
):
    T = get_video_duration(video_path)
    segments = text_entry["segments"]
    N = len(segments)
    if N == 0:
        return None

    video_basename = os.path.basename(video_path)
    shot_segs = shot_map.get(video_basename, [])
    boundaries = boundaries_from_shot_segments(shot_segs, T) if shot_segs else [0.0, T]
    video_segments = merge_boundaries_to_n_segments(boundaries, T, N)

    with tempfile.TemporaryDirectory() as tmp:
        full_wav = os.path.join(tmp, "audio.wav")
        extract_audio_wav(video_path, full_wav, sr=audio_sr)

        dur_sum = total_sum = iou_sum = tv_sum = ta_sum = va_sum = 0.0

        for i, (seg_text, vs) in enumerate(zip(segments, video_segments)):
            seg_video = os.path.join(tmp, f"seg_{i:03d}.mp4")
            seg_audio = os.path.join(tmp, f"seg_{i:03d}.wav")
            cut_video_mp4_keep_audio(video_path, vs.start, vs.end, seg_video)
            cut_audio_wav(full_wav, vs.start, vs.end, seg_audio, sr=audio_sr)

            seg_ok = can_decode_at_least_one_frame(seg_video)
            if not seg_ok:
                fb = _read_frames_in_range(video_path, vs.start, vs.end)
                if fb:
                    cap_tmp = cv2.VideoCapture(video_path)
                    ofps = cap_tmp.get(cv2.CAP_PROP_FPS) or 30.0
                    cap_tmp.release()
                    _write_frames_to_video(fb, seg_video, fps=ofps)
                    seg_av = os.path.join(tmp, f"seg_{i:03d}_av.mp4")
                    try:
                        run_cmd([
                            "ffmpeg", "-y",
                            "-i", seg_video, "-i", seg_audio,
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                            "-shortest", seg_av,
                        ])
                        os.replace(seg_av, seg_video)
                    except Exception:
                        pass
                    seg_ok = can_decode_at_least_one_frame(seg_video)

            text_start = float(seg_text["start"])
            text_end = float(seg_text["end"])
            seg_iou = iou_1d((text_start, text_end), (vs.start, vs.end))
            seg_dur = vs.end - vs.start

            # TV
            try:
                frames = (read_all_frames(seg_video) if seg_ok
                          else _read_frames_in_range(video_path, vs.start, vs.end))
                tv_raw = viclip.score(
                    frames, seg_text.get("video_text", ""),
                    n_segments=n_segments, topk=tv_topk, seg_dur=seg_dur)
            except Exception:
                tv_raw = 0.0
            tv = normalize_cos(tv_raw)

            # TA
            try:
                ta_raw = clap.score(
                    seg_audio, seg_text.get("audio_text", ""),
                    window_sec=window_sec, hop_sec=hop_sec,
                    topk=ta_topk, seg_dur=seg_dur)
            except Exception:
                ta_raw = 0.0
            ta = normalize_cos(ta_raw)

            # VA
            va_raw = imagebind.score(seg_video) if seg_ok else None
            va = normalize_cos(va_raw) if va_raw is not None else 0.0

            dur = max(1e-6, text_end - text_start)
            seg_score = seg_iou * (tv + ta + va) / 3.0
            total_sum += seg_score * dur
            dur_sum += dur
            iou_sum += seg_iou * dur
            tv_sum += tv * dur
            ta_sum += ta * dur
            va_sum += va * dur

        d = max(1e-6, dur_sum)
        return {
            "total_score": total_sum / d,
            "avg_iou": iou_sum / d,
            "avg_tv": tv_sum / d,
            "avg_ta": ta_sum / d,
            "avg_va": va_sum / d,
        }


# ============================================================
# Main
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(SCRIPT_DIR.parents[1] / "Path" / "Video_Path" / "Text-AV Consistency"))
    p.add_argument("--json_dir", type=str, default=str(SCRIPT_DIR / "Json"))
    p.add_argument("--shot_dir", type=str,
                   default=str(SCRIPT_DIR.parents[1] / "Path" / "Shot_Path" / "Text-AV Consistency"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--fnum", type=int, default=8)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--n_segments", type=int, default=2)
    p.add_argument("--tv_topk", type=int, default=1)
    p.add_argument("--audio_sr", type=int, default=48000)
    p.add_argument("--window_sec", type=float, default=5.0)
    p.add_argument("--hop_sec", type=float, default=2.5)
    p.add_argument("--ta_topk", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")
    json_dir = Path(args.json_dir)
    if not json_dir.exists():
        raise RuntimeError(f"json_dir not found: {json_dir}")
    shot_dir = Path(args.shot_dir)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading models...")
    viclip = ViCLIPScorer(device=device_str, fnum=args.fnum, size=args.size)
    clap_scorer = CLAPScorer(device=device_str, audio_sr=args.audio_sr)
    imagebind = ImageBindVAScorer(device=device_str)
    print(f"Models loaded. Device: {device_str}\n")

    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")
    print(f"Found {len(txt_files)} model files\n")

    fmt = lambda x: f"{x:.6f}"

    for txt_file in txt_files:
        model_name = txt_file.stem
        print(f"=====================================")
        print(f"Processing: {model_name}")
        print(f"=====================================")

        video_paths = [ln.strip() for ln in
                       txt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not video_paths:
            print("Empty list, skipping\n")
            continue

        json_path = json_dir / f"{model_name}.json"
        if not json_path.exists():
            print(f"[skip] Json not found: {json_path}\n")
            continue
        text_map = load_text_data(str(json_path))

        shot_map = load_shot_segments_map(str(shot_dir / f"{model_name}.txt"))
        if shot_map:
            print(f"Loaded {len(shot_map)} shot entries")
        else:
            print(f"[warn] No shot data, will use uniform split")

        lines = ["video,total_score,avg_iou,avg_tv,avg_ta,avg_va,video_path"]
        all_total_scores = []
        all_iou, all_tv, all_ta, all_va = [], [], [], []

        for idx, vp in enumerate(video_paths):
            stem = Path(vp).stem
            basename = Path(vp).name
            text_entry = text_map.get(basename)

            if text_entry is None:
                print(f"  [{idx+1}/{len(video_paths)}] {stem}: NO TEXT")
                lines.append(f"{stem},,,,,,{vp}")
                continue

            try:
                r = evaluate_one_video(
                    vp, text_entry, shot_map, viclip, clap_scorer, imagebind,
                    audio_sr=args.audio_sr, n_segments=args.n_segments,
                    tv_topk=args.tv_topk, window_sec=args.window_sec,
                    hop_sec=args.hop_sec, ta_topk=args.ta_topk,
                )
                if r is not None:
                    lines.append(
                        f"{stem},{fmt(r['total_score'])},{fmt(r['avg_iou'])},"
                        f"{fmt(r['avg_tv'])},{fmt(r['avg_ta'])},{fmt(r['avg_va'])},{vp}")
                    all_total_scores.append(r["total_score"])
                    all_iou.append(r["avg_iou"])
                    all_tv.append(r["avg_tv"])
                    all_ta.append(r["avg_ta"])
                    all_va.append(r["avg_va"])
                    print(f"  [{idx+1}/{len(video_paths)}] {stem}: "
                          f"score={r['total_score']:.4f}")
                else:
                    lines.append(f"{stem},,,,,,{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {stem}: NO SEGMENTS")
            except Exception as e:
                lines.append(f"{stem},,,,,,{vp} ERROR: {str(e).replace(',', ';')}")
                print(f"  [{idx+1}/{len(video_paths)}] {stem}: ERROR {e}")

        lines.append("")
        if all_total_scores:
            avg_total = float(np.mean(all_total_scores))
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {avg_total:.6f} (n={len(all_total_scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_path = out_dir / f"score_{model_name}.txt"
        score_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_path}\n")

    print("All done.")


if __name__ == "__main__":
    main()
