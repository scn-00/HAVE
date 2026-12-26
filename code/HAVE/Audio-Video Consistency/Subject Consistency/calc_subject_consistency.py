# calc_subject_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Subject Consistency):
# Evaluates temporal and identity consistency of “core subject (character appearance)” and “speaker voice”
# across the entire timeline in long videos (or generated videos).
# Uses end-to-end pipeline: automatic audio extraction -> ASR recognition and alignment -> smart segmentation
# -> extract DINO/Speaker features per segment and score.
#
# 1. Speech Recognition and Smart Segmentation (ASR & Smart Segmentation):
#    Does not rely on pre-segmented shots, but dynamically segments video based on actual speech content:
#    - Word-level alignment: Uses WhisperX to extract word-level text with high-precision timestamps.
#    - Semantic and pause-based segmentation: Initial segmentation based on punctuation marks (end_punc)
#      and silence pauses between adjacent words (pause_sec, default 0.3s).
#    - Fragment consolidation: Performs merging and filtering on segmented sentences. Sentences shorter than
#      min_dur attempt to merge with following sentence (not exceeding max_dur); extremely short and
#      unmergeable meaningless interjections (shorter than drop_if_less_than) are directly discarded to
#      ensure valid voiceprint extraction in subsequent steps.
#
# 2. Interval Construction:
#    Divides entire video timeline `[0, video_dur]` into two mutually exclusive interval types based on
#    segmentation results:
#    - Audio Interval (speech segment): Valid speech intervals determined by above segmentation step,
#      containing both visual and audio information.
#    - Gap Interval (blank segment): Intervals between adjacent speech segments (or video start/end) not
#      covered by speech (controlled by min_gap_sec). These intervals have no valid speaker voice and
#      contain only visual information.
#
# 3. Visual Subject Consistency (Visual Modality - DINO):
#    Within each Interval, extracts DINO feature vectors (L2 Normalized) frame-by-frame at video frame rate
#    to evaluate stability of visual subject.
#    - Uses dual cosine similarity weighted strategy of “global anchor + local smoothness”:
#      * Global (mean_first): Calculates mean similarity between all frames in current segment and
#        “first frame of entire video (e_video0)”.
#        Purpose: Measures whether subject appearance undergoes “Concept Drift” in long videos, preventing
#        protagonist from becoming a different person in middle/later parts.
#      * Local (mean_prev): Calculates mean similarity between “adjacent frames” within current segment.
#        Purpose: Measures microscopic smoothness of subject motion, preventing severe flickering or
#        abrupt changes between frames.
#    - Visual score formula: V_i = lambda_v * mean_first + (1 - lambda_v) * mean_prev (lambda_v default 0.5)
#
# 4. Audio Speaker Consistency (Audio Modality - SpeakerBrain):
#    For each Audio Interval, extracts 16kHz audio segment and uses ECAPA-TDNN model to evaluate speaker
#    identity (voiceprint) consistency.
#    - Valid segment determination (min_audio_sec):
#      Only segments with duration >= min_audio_sec (default 1.0s) are considered “voiceprint reliable”,
#      pre-filtered into valid_wav_indices. Segments below this threshold cannot extract stable speaker
#      embeddings and are excluded from anchor candidates.
#    - Standard computation (multiple valid speech segments):
#      Uses “global + local” dual anchor strategy. For current segment i (requires i itself valid and i > first_valid_idx):
#        * Global anchor w_first = seg_wavs[first_valid_idx], i.e., first “valid” segment (not necessarily seg_wavs[0]).
#        * Local anchor w_prev: Backtrack from i-1 to find nearest valid segment; if none found through
#          entire backtrack, degrades to w_first.
#      A_i = lambda_a * spk(wav_i, w_first) + (1 - lambda_a) * spk(wav_i, w_prev) (lambda_a default 0.5)
#      Purpose: Ensures current speaker is same person as “first reliable opening speaker” while ensuring
#      voice continuity with most recent reliable voiceprint segment, simultaneously avoiding pollution
#      of entire final_A by overly short opening words (e.g., “Hi.”, “OK”) used as anchors.
#    - Dynamic fallback mechanism (Fallback for Single Valid Segment):
#      If entire video has only 1 valid segment after ASR + threshold filtering (or current segment is
#      exactly first_valid_idx with no earlier comparator), triggers internal slicing fallback: divides
#      that audio segment by fixed window (audio_fallback_window_sec, default 4s) with sliding, calculates
#      mean cosine similarity between adjacent windows as A_i, ensuring single-sentence long videos can
#      still output audio consistency metric.
#

# 5. Cross-modal Fusion:
#    Dynamically fuses visual and audio scores (S_i) at Interval level:
#    - Gap Interval (no valid speech): Directly falls back to pure visual consistency, S_i = V_i.
#    - Audio Interval (contains valid speech): Performs weighted fusion, S_i = w_v * V_i + w_a * A_i
#      (default visual w_v=0.7, audio w_a=0.3). If A_i is missing for any reason, automatically degrades to V_i.
#
# 6. Video-level Aggregation and Output (Duration-weighted Aggregation):
#    - For single video: Does not use simple arithmetic mean, but performs “duration-weighted average”
#      over all valid Intervals.
#      Core formula: final_S = Σ (S_i * dur_i) / Σ dur_i
#      Purpose: Makes core segments occupying longer video duration have greater impact on total score,
#      ignoring extremely short slice noise. Similarly calculates and outputs independent aggregated scores
#      for pure visual (final_V) and pure audio (final_A).
#    - For multiple videos: Aggregates results from all videos in single text list, calculates arithmetic
#      mean (ALL_VIDEOS_AVG_FINAL_*).
#
# ---------------------------------------------------------------------
# Code description:
#
# Input:
#   - --video_dir: Directory storing video lists (.txt), each txt file has one absolute path per line
#     representing a video to process.
#
# Output file structure:
#   - <out_dir>/score_<list_name>.txt : Overall scoring report and average summary for current batch (always generated).
#   - <utts_root>/<video_stem>/segments.csv      : Segmented text and timestamps recognized and cleaned by WhisperX.
#   - <utts_root>/<video_stem>/av_scores_v2.csv  : Detailed per-Interval scores (when write_detail enabled).
#   - <utts_root>/<video_stem>/wavs/*.wav        : Audio slices saved in debug mode (when debug_dump_wavs enabled).
#
# Intermediate artifact saving strategy (determined by debug switch):
#   - When --debug_dump_wavs enabled → Creates utts_root (default ./utts/) and persists all intermediate artifacts,
#                                      retained after processing for manual review / audio slice verification later.
#                                      Can use --utts_root <path> to customize persistence location.
#   - When disabled                  → Uses tempfile.TemporaryDirectory for ephemeral storage, function exit
#                                      cleans entire directory, suitable for large-scale evaluation scenarios to
#                                      avoid accumulating GB-level intermediate files. --utts_root parameter ignored.
#
# Performance Optimization Mechanisms:
#   - Dynamic memory management: After each single-video processing completes, explicitly calls del to release
#     large feature Tensors, ASR model outputs, and VideoReader instances, combined with torch.cuda.empty_cache()
#     and gc.collect() to prevent OOM.
#   - _tmp wav immediately unlinked after loaded into memory (early disk space release),
#     finally block handles cleanup regardless of persistence mode or temporary mode.
# ---------------------------------------------------------------------

import argparse
import csv
import gc
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# NOTE: download_load_model must be imported before heavy libraries like torch/whisperx/decord.
# It pulls in a suite of native extensions like speechbrain/clip/laion_clap/ultralytics. If
# whisperx+decord initialize native backends (OpenMP/thread libraries) first, then importing
# this module will trigger accumulated native ABI conflicts, causing SIGSEGV at import stage.
# Import early to avoid this.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from HAVE.download_load_model import (
    load_dino_from_dir,
    load_speaker_from_dir,
    load_whisperx_asr_from_dir,
    load_whisperx_align_from_dir,
)

import numpy as np

import torch

import torch.nn.functional as F
import torchaudio
import torchvision.transforms as T

import whisperx
from decord import VideoReader, cpu
from PIL import Image


# ==========================
# Containers
# ==========================
@dataclass
class Models:
    asr: Any
    align_model: Any
    align_metadata: dict
    dino: Any
    dino_tfm: Any
    speaker: Any
    device: str


@dataclass
class Interval:
    kind: str          # "audio" or "gap"
    idx: int
    start: float
    end: float
    dur: float
    text: str = ""


# ==========================
# Stage A: ffmpeg + ASR + Sentence Segmentation
# ==========================
def run_ffmpeg_extract_audio(video_in: str, audio_out: str, sr: int = 16000):
    cmd = ["ffmpeg", "-y", "-i", video_in, "-ac", "1", "-ar", str(sr), audio_out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def fmt_ts(t: float) -> str:
    m = int(t // 60)
    s = t - 60 * m
    return f"{m:02d}m{s:06.3f}s"


def safe_name(text: str, maxlen: int = 24) -> str:
    t = re.sub(r"[\\/:*?\"<>|\n\r\t]+", "_", text)
    t = re.sub(r"\s+", "_", t).strip("_")
    return (t[:maxlen] if t else "utt")


def flatten_words(aligned: dict) -> List[Dict]:
    words = []
    for w in aligned.get("word_segments", []):
        if w.get("start") is None or w.get("end") is None:
            continue
        t = (w.get("word") or "").strip()
        if not t:
            continue
        words.append({"start": float(w["start"]), "end": float(w["end"]), "text": t})
    return words


def split_by_punc_and_pause(words: List[Dict], end_punc: re.Pattern, pause_sec: float) -> List[Dict]:
    sentences: List[Dict] = []
    cur = {"start": None, "end": None, "text": ""}

    def flush():
        nonlocal cur
        if cur["start"] is None:
            return
        txt = cur["text"].strip()
        if txt:
            sentences.append({"start": cur["start"], "end": cur["end"], "text": txt})
        cur = {"start": None, "end": None, "text": ""}

    prev_end = None
    for w in words:
        if cur["start"] is None:
            cur["start"] = w["start"]
        if prev_end is not None and (w["start"] - prev_end) >= pause_sec:
            flush()
            cur["start"] = w["start"]
        cur["text"] += w["text"]
        cur["end"] = w["end"]
        prev_end = w["end"]
        if end_punc.search(w["text"]):
            flush()
    flush()
    return sentences


def merge_short_sentences(sentences: List[Dict], min_dur: float, max_dur: float,
                          drop_if_less_than: float) -> List[Dict]:
    merged: List[Dict] = []
    i = 0
    while i < len(sentences):
        s = sentences[i].copy()
        dur = s["end"] - s["start"]
        if dur < drop_if_less_than:
            i += 1
            continue
        while dur < min_dur and i + 1 < len(sentences):
            nxt = sentences[i + 1]
            if (nxt["end"] - s["start"]) > max_dur:
                break
            s["end"] = nxt["end"]
            s["text"] = (s["text"] + " " + nxt["text"]).strip()
            i += 1
            dur = s["end"] - s["start"]
        merged.append(s)
        i += 1
    return merged


def slice_wav_with_pad(full_wav: torch.Tensor, start: float, end: float,
                       sr: int, pad_sec: float) -> Optional[torch.Tensor]:
    """full_wav: [1, T] → [1, T_seg] or None"""
    start_pad = max(0.0, start - pad_sec)
    end_pad = end + pad_sec
    ss = int(start_pad * sr)
    ee = int(end_pad * sr)
    ee = min(ee, full_wav.shape[-1])
    if ee <= ss:
        return None
    return full_wav[:, ss:ee]


def write_segments_csv(csv_path: Path, merged: List[Dict],
                       detected_lang: Optional[str], lang_prob: Optional[float],
                       wav_relpaths: List[str]):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "idx", "start_sec", "end_sec", "duration_sec",
            "text", "wav_relpath", "detected_language", "language_probability"
        ])
        for idx, (s, rel) in enumerate(zip(merged, wav_relpaths)):
            writer.writerow([
                idx,
                s["start"],
                s["end"],
                s["end"] - s["start"],
                s["text"],
                rel,
                detected_lang if detected_lang is not None else "",
                f"{lang_prob:.4f}" if isinstance(lang_prob, (int, float)) else ""
            ])


# ==========================
# Stage D / E: DINO / Speaker
# ==========================
def dino_transform(img_size: int):
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def frame_indices_all(start: float, end: float, fps: float, vlen: int) -> List[int]:
    if end <= start:
        return []
    s = int(np.floor(start * fps))
    e = int(np.ceil(end * fps))
    s = max(0, min(s, vlen - 1))
    e = max(0, min(e, vlen))
    if e <= s:
        return []
    return list(range(s, e))


def extract_dino_embeddings_all_frames(vr: VideoReader, fps: float, start: float, end: float,
                                       model, tfm, device: str, batch_size: int) -> torch.Tensor:
    ids = frame_indices_all(start, end, fps, len(vr))
    if not ids:
        return torch.empty(0, 768)
    feats_all = []
    for i in range(0, len(ids), batch_size):
        chunk = ids[i:i + batch_size]
        frames = vr.get_batch(chunk).asnumpy()
        x = torch.stack([tfm(Image.fromarray(fr)) for fr in frames], dim=0).to(device)
        with torch.no_grad():
            feats = model(x)
            feats = F.normalize(feats, dim=-1, p=2)
        feats_all.append(feats.detach().cpu())
    return torch.cat(feats_all, dim=0) if feats_all else torch.empty(0, 768)


def extract_dino_embedding_one_frame(vr: VideoReader, frame_idx: int,
                                     model, tfm, device: str) -> torch.Tensor:
    frame_idx = int(max(0, min(frame_idx, len(vr) - 1)))
    fr = vr.get_batch([frame_idx]).asnumpy()[0]
    x = tfm(Image.fromarray(fr)).unsqueeze(0).to(device)
    with torch.no_grad():
        e = model(x)
        e = F.normalize(e, dim=-1, p=2).squeeze(0)
    return e.detach().cpu()


def compute_vi_first_prev(embs: torch.Tensor, e_video0: torch.Tensor,
                          lambda_v: float) -> Optional[float]:
    Tn = int(embs.shape[0])
    if Tn < 2:
        return None
    cos_first = torch.sum(embs * e_video0.unsqueeze(0), dim=-1)
    cos_prev = torch.sum(embs[1:] * embs[:-1], dim=-1)
    mean_first = float(cos_first.mean().item())
    mean_prev = float(cos_prev.mean().item())
    return float(lambda_v * mean_first + (1.0 - lambda_v) * mean_prev)


def build_fixed_windows_in_range(start: float, end: float, win_sec: float) -> List[Tuple[float, float]]:
    if end <= start:
        return []
    win = max(0.1, float(win_sec))
    shots = []
    t = start
    while t < end - 1e-6:
        t1 = min(end, t + win)
        if t1 > t + 1e-6:
            shots.append((t, t1))
        t = t1
    return shots


def slice_audio_tensor(wav: torch.Tensor, t0: float, t1: float, sr: int) -> torch.Tensor:
    if wav.dim() == 2:
        wav = wav.squeeze(0)
    start = max(0, int(t0 * sr))
    end = max(0, int(t1 * sr))
    start = min(start, wav.shape[0])
    end = min(end, wav.shape[0])
    if end <= start:
        end = min(wav.shape[0], start + 1)
    return wav[start:end].unsqueeze(0)


def speaker_score_pair(spk_model, wav_a: torch.Tensor, wav_b: torch.Tensor,
                       device: str) -> Optional[float]:
    if wav_a is None or wav_b is None:
        return None
    wa = wav_a.to(device)
    wb = wav_b.to(device)
    if hasattr(spk_model, "verify_batch"):
        try:
            score, _ = spk_model.verify_batch(wa, wb)
            if torch.is_tensor(score):
                return float(score.squeeze().detach().cpu().item())
        except Exception:
            pass
    if hasattr(spk_model, "encode_batch"):
        ea = spk_model.encode_batch(wa)
        eb = spk_model.encode_batch(wb)
    elif callable(spk_model):
        ea = spk_model(wa)
        eb = spk_model(wb)
    else:
        return None
    if isinstance(ea, (list, tuple)):
        ea = ea[0]
    if isinstance(eb, (list, tuple)):
        eb = eb[0]
    ea = F.normalize(ea, dim=-1)
    eb = F.normalize(eb, dim=-1)
    sim = F.cosine_similarity(ea, eb, dim=-1)
    return float(sim.mean().detach().cpu().item())


def compute_audio_fallback_score(wav: torch.Tensor, audio_sr: int, win_sec: float,
                                 spk_model, device: str) -> Optional[float]:
    if wav is None:
        return None
    dur = float(wav.shape[-1] / audio_sr) if wav.shape[-1] > 0 else 0.0
    windows = build_fixed_windows_in_range(0.0, dur, win_sec)
    if len(windows) < 2:
        return None
    scores = []
    for (s0, e0), (s1, e1) in zip(windows[:-1], windows[1:]):
        w0 = slice_audio_tensor(wav, s0, e0, audio_sr)
        w1 = slice_audio_tensor(wav, s1, e1, audio_sr)
        sc = speaker_score_pair(spk_model, w0, w1, device)
        if sc is not None:
            scores.append(sc)
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def build_intervals(seg_meta: List[Dict], video_dur: float, min_gap_sec: float) -> List[Interval]:
    intervals: List[Interval] = []
    cur = 0.0
    gap_id = 0
    for i, s in enumerate(seg_meta):
        st = max(0.0, float(s["start"]))
        ed = min(video_dur, float(s["end"]))
        if ed <= st:
            continue
        if st > cur and (st - cur) >= min_gap_sec:
            intervals.append(Interval(kind="gap", idx=gap_id, start=cur, end=st, dur=st - cur))
            gap_id += 1
        intervals.append(Interval(
            kind="audio", idx=i, start=st, end=ed, dur=ed - st,
            text=s.get("text", ""),
        ))
        cur = max(cur, ed)
    if video_dur > cur and (video_dur - cur) >= min_gap_sec:
        intervals.append(Interval(kind="gap", idx=gap_id, start=cur, end=video_dur, dur=video_dur - cur))
    return intervals


# ==========================
# Single Video End-to-End
# ==========================
def process_one_video(video_path: Path, models: Models, args
                      ) -> Tuple[Optional[float], Optional[float], Optional[float], Dict]:
    stem = video_path.stem

    full_wav: Optional[torch.Tensor] = None
    seg_wavs: List[Optional[torch.Tensor]] = []
    seg_meta: List[Dict] = []
    vr: Optional[VideoReader] = None
    e_video0: Optional[torch.Tensor] = None
    result = None
    aligned = None

    # Save on-demand: If --debug_dump_wavs enabled, persist intermediate artifacts to utts_root/<stem>/;
    # Otherwise use tempfile (use and delete immediately), function exit auto-cleans entire directory
    if args.debug_dump_wavs:
        out_dir = Path(args.utts_root) / stem
        out_dir.mkdir(parents=True, exist_ok=True)
        tempdir = None
    else:
        tempdir = tempfile.TemporaryDirectory(prefix=f"subj_consistency_{safe_name(stem, 32)}_")
        out_dir = Path(tempdir.name)
    tmp_wav = out_dir / f"_tmp_{stem}_16k_mono.wav"

    try:
        # ===== Stage A: ffmpeg + ASR + Sentence Segmentation =====
        run_ffmpeg_extract_audio(str(video_path), str(tmp_wav), sr=args.audio_sr)

        result = models.asr.transcribe(str(tmp_wav), language="en", batch_size=16)
        detected_lang = result.get("language", None)
        lang_prob = result.get("language_probability", None)

        aligned = whisperx.align(
            result["segments"], models.align_model, models.align_metadata,
            str(tmp_wav), models.device,
        )
        words = flatten_words(aligned)
        # Empty words / merged does not exit: subsequent build_intervals will produce a
        # gap covering entire video timeline, at least can provide pure visual consistency final_V
        if words:
            sentences = split_by_punc_and_pause(words, args.end_punc, args.pause_sec)
            merged = merge_short_sentences(sentences, args.min_dur, args.max_dur, args.drop_if_less_than)
        else:
            sentences = []
            merged = []

        # ===== Stage B: Load complete wav into memory =====
        full_wav, sr_loaded = torchaudio.load(str(tmp_wav))
        if sr_loaded != args.audio_sr:
            full_wav = torchaudio.functional.resample(full_wav, sr_loaded, args.audio_sr)
            sr_loaded = args.audio_sr
        if full_wav.shape[0] > 1:
            full_wav = full_wav.mean(dim=0, keepdim=True)

        # ===== Stage C: Slice in-memory segment wav (optional disk write) =====
        wavs_dir = out_dir / args.wavs_subdir if args.debug_dump_wavs else None
        if wavs_dir is not None:
            wavs_dir.mkdir(parents=True, exist_ok=True)

        wav_relpaths: List[str] = []
        for idx, s in enumerate(merged):
            seg_wav = slice_wav_with_pad(full_wav, s["start"], s["end"], sr_loaded, args.pad_sec)
            seg_wavs.append(seg_wav)
            seg_meta.append({
                "idx": idx, "start": s["start"], "end": s["end"],
                "dur": s["end"] - s["start"], "text": s["text"],
            })
            if args.debug_dump_wavs and seg_wav is not None and wavs_dir is not None:
                fn = f"{idx:04d}_{fmt_ts(s['start'])}__{fmt_ts(s['end'])}_{safe_name(s['text'])}.wav"
                fpath = wavs_dir / fn
                torchaudio.save(str(fpath), seg_wav, sr_loaded)
                wav_relpaths.append(str(fpath.relative_to(out_dir)))
            else:
                wav_relpaths.append("")

        # Write segments.csv
        csv_path = out_dir / args.seg_csv_name
        write_segments_csv(csv_path, merged, detected_lang, lang_prob, wav_relpaths)

        # Delete temporary wav after use, early disk space release (tempdir.cleanup also handles cleanup)
        try:
            tmp_wav.unlink()
        except FileNotFoundError:
            pass

        # ===== Stage D: Video info + intervals =====
        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        fps = float(vr.get_avg_fps())
        vlen = len(vr)
        video_dur = float(vlen / fps) if fps > 0 else 0.0
        intervals = build_intervals(seg_meta, video_dur, args.min_gap_sec)

        # ===== Stage E: Score V/A/S per interval =====
        e_video0 = extract_dino_embedding_one_frame(vr, 0, models.dino, models.dino_tfm, models.device)

        # Pre-compute valid speech segment indices (length >= min_audio_sec considered "voiceprint reliable")
        valid_wav_indices = [
            i for i, w in enumerate(seg_wavs)
            if w is not None and seg_meta[i]["dur"] >= args.min_audio_sec
        ]
        # Global anchor: Take first "valid" segment (not literal seg_wavs[0])
        first_valid_idx = valid_wav_indices[0] if valid_wav_indices else None

        # Speaker fallback: When valid segment count <= 1, perform window slice fallback on that segment
        fallback_audio_score = None
        if 0 < len(valid_wav_indices) <= 1:
            idx0 = valid_wav_indices[0]
            fallback_audio_score = compute_audio_fallback_score(
                seg_wavs[idx0], audio_sr=args.audio_sr,
                win_sec=args.audio_fallback_window_sec,
                spk_model=models.speaker, device=models.device,
            )

        detail_rows: List[List] = []
        num_s = den_s = num_v = den_v = num_a = den_a = 0.0

        for it in intervals:
            try:
                embs_v = extract_dino_embeddings_all_frames(
                    vr, fps, it.start, it.end,
                    models.dino, models.dino_tfm, models.device, args.dino_batch,
                )
            except Exception as e:
                return None, None, None, {
                    "reason": "decode_error", "video_path": str(video_path),
                    "error": repr(e),
                }

            vi = compute_vi_first_prev(embs_v, e_video0, args.lambda_v)

            ai = None
            if it.kind == "audio":
                i = it.idx
                w_cur = seg_wavs[i] if seg_meta[i]["dur"] >= args.min_audio_sec else None
                if w_cur is not None and first_valid_idx is not None:
                    if i > first_valid_idx:
                        # Backtrack to find nearest valid prev segment (length >= min_audio_sec)
                        prev_valid_idx = next(
                            (j for j in range(i - 1, -1, -1)
                             if seg_wavs[j] is not None
                             and seg_meta[j]["dur"] >= args.min_audio_sec),
                            None,
                        )
                        w_first = seg_wavs[first_valid_idx]
                        # When prev cannot be found by backtracking, degrade to using first as prev (lambda_a temporarily disabled)
                        w_prev = seg_wavs[prev_valid_idx] if prev_valid_idx is not None else w_first
                        cos_first = speaker_score_pair(models.speaker, w_cur, w_first, models.device)
                        cos_prev = speaker_score_pair(models.speaker, w_cur, w_prev, models.device)
                        if cos_first is not None and cos_prev is not None:
                            ai = args.lambda_a * cos_first + (1.0 - args.lambda_a) * cos_prev
                    elif i == first_valid_idx and fallback_audio_score is not None:
                        # Current segment is the global first valid segment, no earlier comparator → window slice fallback
                        ai = fallback_audio_score

            si = None
            if vi is not None:
                if it.kind == "gap":
                    si = vi
                else:
                    if it.idx == 0 or ai is None:
                        si = vi
                    else:
                        si = args.w_v * vi + args.w_a * ai

            if it.dur > 0:
                if vi is not None:
                    num_v += vi * it.dur
                    den_v += it.dur
                if ai is not None:
                    num_a += ai * it.dur
                    den_a += it.dur
                if si is not None:
                    num_s += si * it.dur
                    den_s += it.dur

            if args.write_detail:
                detail_rows.append([
                    it.kind, it.idx,
                    f"{it.start:.3f}", f"{it.end:.3f}", f"{it.dur:.3f}",
                    int(embs_v.shape[0]),
                    "" if vi is None else f"{vi:.6f}",
                    "" if ai is None else f"{ai:.6f}",
                    "" if si is None else f"{si:.6f}",
                    it.text if it.kind == "audio" else "",
                ])
            del embs_v

        final_S = num_s / den_s if den_s > 0 else None
        final_V = num_v / den_v if den_v > 0 else None
        final_A = num_a / den_a if den_a > 0 else None

        if args.write_detail:
            detail_csv = out_dir / "av_scores_v2.csv"
            with open(detail_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["kind", "idx", "start", "end", "dur", "num_frames",
                            "v_i", "a_i(first+prev)", "s_i", "text"])
                w.writerows(detail_rows)

        print(f"  raw sentences: {len(sentences)}  merged: {len(merged)}  intervals: {len(intervals)}")
        if detected_lang is not None:
            if isinstance(lang_prob, (int, float)):
                print(f"  language: {detected_lang} (prob={lang_prob:.3f})")
            else:
                print(f"  language: {detected_lang}")

        return final_S, final_V, final_A, {
            "video_path": str(video_path),
            "video_dur": video_dur,
            "num_intervals": len(intervals),
            "num_audio_segments": len(merged),
        }

    except Exception as e:
        return None, None, None, {
            "reason": "exception", "video_path": str(video_path),
            "error": repr(e),
        }
    finally:
        if tempdir is not None:
            # Temporary mode: Clean entire temporary working directory (includes _tmp wav, segments.csv, av_scores_v2.csv, etc.)
            try:
                tempdir.cleanup()
            except Exception:
                pass
        else:
            # Persistence mode: Keep artifacts under utts_root/<stem>/, but fallback delete tmp wav (exception path)
            try:
                if tmp_wav.exists():
                    tmp_wav.unlink()
            except Exception:
                pass
        # Release segment-level variables
        del full_wav, seg_wavs, seg_meta, vr, e_video0, result, aligned
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


# ==========================
# Arguments & Entry Point
# ==========================
def parse_args():
    p = argparse.ArgumentParser()

    # paths
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument("--video_dir", type=str,
                   default=str(_have_root / "Path" / "Video_Path" / "Subject Consistency"),
                   help="Directory containing video list .txt files, each line is a full video path")
    p.add_argument("--out_dir", type=str, default="Score",
                   help="Output directory for score_<list_name>.txt (relative paths based on script directory)")
    p.add_argument("--utts_root", type=str, default="utts",
                   help="Intermediate artifact persistence directory (only effective with --debug_dump_wavs); relative paths based on script directory")
    p.add_argument("--seg_csv_name", type=str, default="segments.csv")

    # Stage A: ASR / segmentation
    p.add_argument("--end_punc", type=str, default=r"[。！？!?\.]+$",
                   help=r"Sentence-ending punctuation regex (default: [。！？!?\.]+$)")
    p.add_argument("--pause_sec", type=float, default=0.3,
                   help="Adjacent word silence >= this value triggers sentence break (default 0.3s)")
    p.add_argument("--min_dur", type=float, default=1.2,
                   help="Minimum sentence merge target (default 1.2s)")
    p.add_argument("--max_dur", type=float, default=12.0,
                   help="Merge upper limit (default 12.0s)")
    p.add_argument("--drop_if_less_than", type=float, default=0.45,
                   help="Drop sentence if duration less than this value (default 0.45s)")
    p.add_argument("--pad_sec", type=float, default=0.10,
                   help="Extend both ends when slicing audio (default 0.10s)")
    p.add_argument("--debug_dump_wavs", action="store_true",
                   help="Debug mode: When enabled, creates utts_root directory and persists all intermediate artifacts "
                        "(segments.csv / av_scores_v2.csv / wavs/*.wav); default off, all use tempfile (use and delete immediately)")
    p.add_argument("--wavs_subdir", type=str, default="wavs",
                   help="Subdirectory name when --debug_dump_wavs enabled")

    # Stage E: Scoring
    p.add_argument("--write_detail", action="store_true", help="Write detailed score csv")
    p.add_argument("--no_write_detail", action="store_false", dest="write_detail")
    p.set_defaults(write_detail=True)
    p.add_argument("--lambda_v", type=float, default=0.5,
                   help="First frame weight in visual similarity (default 0.5)")
    p.add_argument("--w_v", type=float, default=0.7, help="Fusion visual weight")
    p.add_argument("--w_a", type=float, default=0.3, help="Fusion audio weight")
    p.add_argument("--lambda_a", type=float, default=0.5,
                   help="First segment weight in audio similarity (default 0.5)")
    p.add_argument("--min_gap_sec", type=float, default=0.0,
                   help="Ignore gap if duration less than this value")
    p.add_argument("--dino_batch", type=int, default=64)
    p.add_argument("--dino_img_size", type=int, default=224)
    p.add_argument("--audio_sr", type=int, default=16000,
                   help="ffmpeg audio extraction and speaker model sample rate")
    p.add_argument("--min_audio_sec", type=float, default=1.0,
                   help="Do not compute speaker similarity if segment duration less than this value")
    p.add_argument("--audio_fallback_window_sec", type=float, default=4.0,
                   help="Window fallback length when only 1 audio segment exists")

    args = p.parse_args()
    args.end_punc = re.compile(args.end_punc)
    return args


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    video_dir = Path(args.video_dir)
    if not video_dir.exists():
        raise RuntimeError(f"video_dir not found: {video_dir}")

    txt_files = sorted(video_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {video_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # utts_root: Only create and persist intermediate artifacts when --debug_dump_wavs enabled
    # Otherwise keep as None, process_one_video will use tempfile (use and delete immediately)
    if args.debug_dump_wavs:
        utts_root = Path(args.utts_root) if args.utts_root else SCRIPT_DIR / "utts"
        if not utts_root.is_absolute():
            utts_root = SCRIPT_DIR / utts_root
        utts_root.mkdir(parents=True, exist_ok=True)
        args.utts_root = str(utts_root)
        print(f"Debug mode ON: intermediate artifacts will be persisted to: {utts_root}")
    else:
        args.utts_root = None
        print("Debug mode OFF: intermediate artifacts will be discarded (tempfile mode). "
              "Pass --debug_dump_wavs to persist.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "float32"

    print("Loading models ...")
    try:
        asr = load_whisperx_asr_from_dir(device=device, compute_type=compute_type)
    except Exception:
        asr = whisperx.load_model("large-v3", device=device, compute_type=compute_type, vad_method="silero")
    align_model, align_metadata = load_whisperx_align_from_dir(language_code="en", device=device)
    dino = load_dino_from_dir()
    dino_tfm = dino_transform(args.dino_img_size)
    speaker = load_speaker_from_dir()
    print("Models loaded.\n")

    models = Models(
        asr=asr, align_model=align_model, align_metadata=align_metadata,
        dino=dino, dino_tfm=dino_tfm, speaker=speaker, device=device,
    )

    for txt_file in txt_files:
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

        lines = ["video,final_S,final_V,final_A,video_dur,num_audio_segments,num_intervals,video_path"]
        finals_s, finals_v, finals_a = [], [], []

        for vp in videos:
            stem = vp.stem
            print(f"Processing: {stem}")
            try:
                S, V, A, meta = process_one_video(vp, models, args)
            except Exception as e:
                lines.append(f"{stem},,,,,,,{str(vp)} ERROR: {str(e).replace(',', ';')}")
                print(f"  [FAIL] {repr(e)}")
                continue

            if meta.get("reason") in ("exception", "decode_error", "asr_no_words", "no_merged_sentences"):
                print(f"  [FAIL] {meta.get('reason')} | {meta.get('error', '')}")
            else:
                print(f"  [OK] S={S} V={V} A={A}")

            if S is not None: finals_s.append(S)
            if V is not None: finals_v.append(V)
            if A is not None: finals_a.append(A)

            lines.append(
                f"{stem},"
                f"{'' if S is None else f'{S:.6f}'},"
                f"{'' if V is None else f'{V:.6f}'},"
                f"{'' if A is None else f'{A:.6f}'},"
                f"{meta.get('video_dur', 0):.3f},"
                f"{meta.get('num_audio_segments', '')},"
                f"{meta.get('num_intervals', '')},"
                f"{meta.get('video_path', '')}"
            )

        lines.append("")
        lines.append(
            f"ALL_VIDEOS_AVG_FINAL_S = {float(np.mean(finals_s)):.6f} (n={len(finals_s)})"
            if finals_s else "ALL_VIDEOS_AVG_FINAL_S = none"
        )
        lines.append(
            f"ALL_VIDEOS_AVG_FINAL_V = {float(np.mean(finals_v)):.6f} (n={len(finals_v)})"
            if finals_v else "ALL_VIDEOS_AVG_FINAL_V = none"
        )
        lines.append(
            f"ALL_VIDEOS_AVG_FINAL_A = {float(np.mean(finals_a)):.6f} (n={len(finals_a)})"
            if finals_a else "ALL_VIDEOS_AVG_FINAL_A = none"
        )

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
