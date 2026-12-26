# calc_action_consistency_v2.py
# ---------------------------------------------------------------------
# Core Processing Logic (Action Consistency v2 — WhisperX + LLM + ViCLIP):
# Two-stage pipeline evaluating whether visual actions match narrated actions:
#   Stage 1 (Audio -> Narrated Action Events):
#     - Decode 16kHz mono audio via FFmpeg pipe into memory.
#     - Run WhisperX ASR + word-level forced alignment to obtain word timestamps.
#     - Prompt an LLM to extract visually observable action sentences anchored
#       to word token spans.
#   Stage 2 (Temporal Window Visual Matching):
#     - Expand each event's timestamp span by +/- delta_sec.
#     - Slide candidate video windows across the expanded interval, encode frames
#       and action sentences with ViCLIP, and find the highest cosine similarity.
#     - Map the mean event cosine similarity from [-1, 1] to [0, 1] via (sim + 1) / 2.
# ---------------------------------------------------------------------

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[2]))

from download_load_model import (
    load_viclip_from_dir,
    load_whisperx_align_from_dir,
    load_whisperx_asr_from_dir,
)


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 120


# =============================================================================
# Utils
# =============================================================================
def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return float(out)


def expand_interval(s: float, e: float, delta: float, duration: Optional[float] = None):
    s2, e2 = s - delta, e + delta
    if duration is not None:
        s2 = max(0.0, s2)
        e2 = min(duration, e2)
    return (s2, e2)


def clamp_interval(s: float, e: float, duration: float):
    s = max(0.0, s)
    e = min(duration, e)
    if e < s:
        e = s
    return s, e


def _safe_stem(name: str) -> str:
    s = Path(name).stem
    return re.sub(r"[^\w\-.]+", "_", s)


# =============================================================================
# Audio extraction to memory
# =============================================================================
def extract_audio_to_memory(video_path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "pipe:1",
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0


# =============================================================================
# Video frame decoding
# =============================================================================
def decode_contiguous_clip_frames_by_sec(
    video_path: str,
    clip_start: float,
    clip_sec: float,
    target_fps: int,
    duration: Optional[float] = None,
    pad_last: bool = True,
) -> List[np.ndarray]:
    if duration is None:
        duration = get_video_duration(video_path)

    clip_start = max(0.0, min(duration, clip_start))
    clip_end = min(duration, clip_start + clip_sec)
    if clip_end <= clip_start + 1e-6:
        return []

    clip_frames = max(1, int(round(clip_sec * target_fps)))
    times = clip_start + np.arange(clip_frames) / float(target_fps)
    times = np.clip(times, 0.0, max(0.0, duration - 1e-3))

    cap = cv2.VideoCapture(video_path)
    frames = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    if pad_last and len(frames) > 0 and len(frames) < clip_frames:
        frames += [frames[-1]] * (clip_frames - len(frames))

    return frames


# =============================================================================
# ASR with WhisperX
# =============================================================================
def asr_with_word_timestamps(
    video_path: str,
    asr_model,
    device: str,
    audio_sr: int,
    align_cache: Dict,
    language: Optional[str] = None,
) -> Dict:
    import whisperx

    audio_np = extract_audio_to_memory(video_path, sr=audio_sr)

    result = asr_model.transcribe(audio_np, batch_size=16, language=language)
    lang = result.get("language", language) or "unknown"

    if lang not in align_cache:
        try:
            align_model, metadata = load_whisperx_align_from_dir(
                language_code=lang, device=device
            )
            align_cache[lang] = (align_model, metadata)
        except Exception:
            print(f"  [WARN] No alignment model for '{lang}', retrying with English...")
            result = asr_model.transcribe(audio_np, batch_size=16, language="en")
            lang = "en"
            if lang not in align_cache:
                align_model, metadata = load_whisperx_align_from_dir(
                    language_code=lang, device=device
                )
                align_cache[lang] = (align_model, metadata)

    align_model, metadata = align_cache[lang]
    aligned = whisperx.align(
        result["segments"], align_model, metadata, audio_np, device
    )
    aligned["language"] = lang
    return aligned


def words_flatten(aligned: Dict) -> List[Dict]:
    out = []
    for seg in aligned.get("segments", []):
        for w in seg.get("words", []) or []:
            if w.get("word") is None:
                continue
            token = str(w["word"]).strip()
            if not token:
                continue
            out.append({
                "word": token,
                "start": float(w.get("start", seg["start"])),
                "end": float(w.get("end", seg["end"])),
            })
    return out


# =============================================================================
# LLM API: extract narrated visual events
# =============================================================================
@dataclass
class NarratedEvent:
    canonical_en: str
    original: str
    start: float
    end: float
    confidence: float


def call_api_with_retry(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int,
    max_retries: int = 3,
) -> Dict[str, Any]:
    import requests

    last_error = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last_error = f"API failed: {r.status_code} {r.text[:500]}"
            print(f"    API call failed (attempt {attempt + 1}/{max_retries}): status={r.status_code}")
        except Exception as e:
            last_error = str(e)
            print(f"    API exception (attempt {attempt + 1}/{max_retries}): {last_error}")

        if attempt < max_retries - 1:
            time.sleep(2 ** attempt)

    raise RuntimeError(f"API failed after {max_retries} attempts: {last_error}")


def _extract_json_array(text: str):
    text = re.sub(r"```(json)?", "", text, flags=re.IGNORECASE).strip()
    start = text.find("[")
    if start < 0:
        raise ValueError("No JSON array '[' found in output.")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("JSON array not closed.")


def llm_extract_events(
    words: List[Dict],
    language: str,
    cfg: LLMConfig,
) -> List[Dict]:
    tokens = [w["word"] for w in words]
    indexed = "\n".join([f"{i}: {t}" for i, t in enumerate(tokens)])

    system = (
        "You are an information extraction engine.\n"
        "Extract ONLY visually observable actions/events described by the narrator.\n"
        "Return each action as a COMPLETE ENGLISH SENTENCE with the correct subject.\n"
        "Infer the subject from ASR context: it could be a person, animal, vehicle, machine, etc.\n"
        "Examples of good canonical_en:\n"
        "  'A woman pours steamed milk into the cup.'\n"
        "  'The cat jumps onto the kitchen counter.'\n"
        "  'The car drifts around the corner at high speed.'\n"
        "  'A man lifts the dumbbell above his head.'\n"
        "Examples of BAD canonical_en (reject these):\n"
        "  'mix' (single verb, no subject, no object)\n"
        "  'pour milk' (no subject)\n"
        "  'A person does something' (too vague)\n"
        "Use token indices to mark the phrase span in the ASR tokens.\n"
        "Output STRICT JSON array only (no extra text)."
    )

    user = f"""ASR language: {language}

ASR tokens with indices:
{indexed}

Return a JSON array. Each item:
  canonical_en: string   # A complete natural English sentence (subject + verb + object/complement)
  original: string       # the original ASR text span
  start_word_idx: int    # index of first token of the action phrase in ASR
  end_word_idx: int      # index of last token of the action phrase (inclusive)
  confidence: float 0~1

Rules:
- Prefer 1~4 events for a ~10 second clip.
- canonical_en MUST be a complete English sentence with subject + verb + object.
- Infer the correct subject from context (person/animal/vehicle/object). Use specific terms when possible (e.g. "the chef", "a child", "the dog") rather than generic "a person".
- If the ASR lacks an explicit object, infer the most plausible one from surrounding context.
- Exclude non-visual mental verbs (think/feel/know) and fillers.
- The token span (start_word_idx ~ end_word_idx) should cover the action-related tokens.
- If no clear visual action exists, output [].
- Output STRICT JSON array only."""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    }
    payload = {
        "model": cfg.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 2048,
    }

    max_retries = 3
    last_error = None

    for attempt in range(max_retries):
        try:
            result = call_api_with_retry(url, headers, payload, cfg.timeout_sec, max_retries=1)
            response = result["choices"][0]["message"]["content"].strip()
            return _extract_json_array(response)
        except Exception as e:
            last_error = str(e)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"LLM event extraction failed: {last_error}")


def events_from_llm(words: List[Dict], llm_events: List[Dict]) -> List[NarratedEvent]:
    out = []
    n = len(words)
    for e in llm_events:
        if not isinstance(e, dict):
            continue
        if "start_word_idx" not in e or "end_word_idx" not in e or "canonical_en" not in e:
            continue

        sidx = max(0, min(n - 1, int(e["start_word_idx"])))
        eidx = max(0, min(n - 1, int(e["end_word_idx"])))
        if eidx < sidx:
            sidx, eidx = eidx, sidx

        start = float(words[sidx]["start"])
        end = float(words[eidx]["end"])
        out.append(NarratedEvent(
            canonical_en=str(e["canonical_en"]).strip(),
            original=str(e.get("original", "")).strip(),
            start=start,
            end=end,
            confidence=float(e.get("confidence", 0.5)),
        ))
    return out


# =============================================================================
# ViCLIP wrapper
# =============================================================================
class ViCLIPWrapper(torch.nn.Module):
    def __init__(self, clip, tokenizer, device: str):
        super().__init__()
        self.clip = clip
        self.tokenizer = tokenizer
        self.device = device
        self.v_mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
        self.v_std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)

    def _normalize_np(self, data: np.ndarray) -> np.ndarray:
        return (data / 255.0 - self.v_mean) / self.v_std

    def frames2tensor(self, frames_rgb: List[np.ndarray], target_size=(224, 224)) -> torch.Tensor:
        T = 8
        n = len(frames_rgb)
        if n <= 0:
            raise ValueError("Empty frames_rgb")

        if n == T:
            sel = list(range(n))
        elif n < T:
            sel = list(range(n)) + [n - 1] * (T - n)
        else:
            sel = np.linspace(0, n - 1, T).astype(int).tolist()

        frames_rgb = [cv2.resize(frames_rgb[i], target_size) for i in sel]
        tube = [np.expand_dims(self._normalize_np(x), axis=(0, 1)) for x in frames_rgb]
        tube = np.concatenate(tube, axis=1)
        tube = np.transpose(tube, (0, 1, 4, 2, 3))
        return torch.from_numpy(tube).to(self.device, non_blocking=True).float()

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        self.clip = self.clip.to(self.device).eval()
        cache = {}
        feats = []
        for t in texts:
            ft = self.clip.get_text_features(t, self.tokenizer, cache)
            cache[t] = ft
            feats.append(ft)
        feats = torch.cat(feats, dim=0)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.detach().cpu()

    @torch.no_grad()
    def encode_video(self, clips: List[List[np.ndarray]]) -> torch.Tensor:
        self.clip = self.clip.to(self.device).eval()
        out = []
        for frames_rgb in clips:
            if not frames_rgb:
                continue
            vid_tensor = self.frames2tensor(frames_rgb)
            vf = self.clip.get_vid_features(vid_tensor)
            out.append(vf)
        if not out:
            return torch.empty((0, 1))
        feats = torch.cat(out, dim=0)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.detach().cpu()


# =============================================================================
# Event scoring (sliding window search)
# =============================================================================
def score_event_in_range(
    viclip: ViCLIPWrapper,
    video_path: str,
    event: NarratedEvent,
    text_embed_1: torch.Tensor,
    duration: float,
    delta: float,
    target_fps: int,
    clip_secs: Tuple[float, ...],
    stride_sec: float,
    max_windows: int,
    batch_size: int,
):
    rs, re_ = expand_interval(event.start, event.end, delta, duration)
    rs, re_ = clamp_interval(rs, re_, duration)
    if re_ <= rs + 1e-3:
        return None

    t = text_embed_1.view(1, -1)

    full_len = max(1e-6, re_ - rs)
    full_frames = decode_contiguous_clip_frames_by_sec(
        video_path=video_path,
        clip_start=rs,
        clip_sec=full_len,
        target_fps=target_fps,
        duration=duration,
        pad_last=True,
    )
    if len(full_frames) == 0:
        return None

    v_full = viclip.encode_video([full_frames])
    if v_full.numel() == 0:
        return None
    best_score = float((t @ v_full.T).item())
    best_clip = (float(rs), float(re_))
    best_len = float(full_len)

    cand_by_L: Dict[float, List[Tuple[float, float, float]]] = {}
    total = 0
    range_len = re_ - rs

    for L in clip_secs:
        if L <= 0 or range_len < L:
            continue
        latest_start = re_ - L
        n = int(np.floor((latest_start - rs) / stride_sec)) + 1
        cands = [(rs + i * stride_sec, rs + i * stride_sec + L, L) for i in range(n)]
        if cands:
            cand_by_L[float(L)] = cands
            total += len(cands)

    if total == 0:
        return {
            "range": (rs, re_),
            "clip": best_clip,
            "score": float(best_score),
            "clip_len": float(best_len),
            "num_candidates": 0,
        }

    if total > max_windows:
        all_cands = []
        for cands in cand_by_L.values():
            all_cands.extend(cands)
        idx = np.linspace(0, len(all_cands) - 1, max_windows).astype(int).tolist()
        kept = [all_cands[i] for i in idx]
        cand_by_L = {}
        for cs, ce, L in kept:
            cand_by_L.setdefault(float(L), []).append((cs, ce, L))
        total = len(kept)

    for L, cands in cand_by_L.items():
        cands = sorted(cands, key=lambda x: x[0])
        for b in range(0, len(cands), batch_size):
            batch_meta = cands[b : b + batch_size]

            batch_frames = []
            batch_meta_kept = []
            for cs, ce, _L in batch_meta:
                frames = decode_contiguous_clip_frames_by_sec(
                    video_path=video_path,
                    clip_start=cs,
                    clip_sec=_L,
                    target_fps=target_fps,
                    duration=duration,
                    pad_last=True,
                )
                if not frames:
                    continue
                batch_frames.append(frames)
                batch_meta_kept.append((cs, ce, _L))

            if not batch_frames:
                continue

            v = viclip.encode_video(batch_frames)
            if v.numel() == 0:
                continue

            sims = (t @ v.T).view(-1).numpy()
            bi = int(np.argmax(sims))
            score = float(sims[bi])
            if score > best_score:
                best_score = score
                cs, ce, _L = batch_meta_kept[bi]
                best_clip = (float(cs), float(ce))
                best_len = float(_L)

    return {
        "range": (rs, re_),
        "clip": best_clip,
        "score": float(best_score),
        "clip_len": float(best_len),
        "num_candidates": int(total),
    }


def evaluate(matches: List[Dict]):
    sims = [m["best"]["score"] for m in matches]
    raw_mean = float(np.mean(sims)) if sims else 0.0
    normalized = max(0.0, min(1.0, (raw_mean + 1.0) / 2.0))
    return {
        "num_events": len(matches),
        "mean_sim_raw": raw_mean,
        "mean_sim": normalized,
    }


# =============================================================================
# Full pipeline for one video
# =============================================================================
def pipeline_action_consistency(
    video_path: str,
    viclip: ViCLIPWrapper,
    asr_model,
    align_cache: Dict,
    llm_cfg: LLMConfig,
    *,
    device: str,
    audio_sr: int,
    asr_language: Optional[str],
    delta: float,
    conf_th: float,
    target_fps: int,
    clip_secs: Tuple[float, ...],
    stride_sec: float,
    max_windows: int,
    batch_size: int,
) -> Dict[str, Any]:
    video_name = Path(video_path).stem
    duration = get_video_duration(video_path)

    print(f"  [{video_name}] duration: {duration:.2f}s")

    aligned = asr_with_word_timestamps(
        video_path=video_path,
        asr_model=asr_model,
        device=device,
        audio_sr=audio_sr,
        align_cache=align_cache,
        language=asr_language,
    )
    lang = aligned.get("language", asr_language) or "unknown"
    words = words_flatten(aligned)

    asr_text = " ".join(w["word"] for w in words)
    print(f"  [{video_name}] ASR lang={lang}, words={len(words)}")
    print(f"  [{video_name}] ASR: {asr_text[:200]}{'...' if len(asr_text) > 200 else ''}")

    if len(words) < 3:
        return {"error": "ASR produced too few words", "duration": duration}

    llm_events = llm_extract_events(words, language=lang, cfg=llm_cfg)
    events = events_from_llm(words, llm_events)

    print(f"  [{video_name}] extracted {len(events)} events (before filter)")
    for ev in events:
        print(f"    [{ev.start:.2f}s~{ev.end:.2f}s] conf={ev.confidence:.2f} | {ev.canonical_en!r}")

    events = [e for e in events if e.confidence >= conf_th]
    print(f"  [{video_name}] after filter (conf>={conf_th}): {len(events)} events")

    if not events:
        return {"error": "No narrated events extracted", "duration": duration}

    texts = [e.canonical_en for e in events]
    text_embeds = viclip.encode_text(texts)

    matches = []
    for i, ev in enumerate(events):
        out = score_event_in_range(
            viclip=viclip,
            video_path=video_path,
            event=ev,
            text_embed_1=text_embeds[i],
            duration=duration,
            delta=delta,
            target_fps=target_fps,
            clip_secs=clip_secs,
            stride_sec=stride_sec,
            max_windows=max_windows,
            batch_size=batch_size,
        )
        if out is None:
            continue
        print(f"    score={out['score']:.4f} | {ev.canonical_en!r}")
        matches.append({"event": ev, "best": out})

    if not matches:
        return {"error": "No events successfully scored", "duration": duration}

    metrics = evaluate(matches)
    print(f"  [{video_name}] mean_sim={metrics['mean_sim']:.4f} ({metrics['num_events']} events)")

    return {
        "video": video_path,
        "duration": duration,
        "metrics": metrics,
        "num_events": metrics["num_events"],
    }


# =============================================================================
# CLI
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Action Consistency Evaluation v2 (WhisperX + LLM + ViCLIP)"
    )

    p.add_argument(
        "--txt_dir",
        type=str,
        default=str(SCRIPT_DIR.parents[2] / "Path" / "Video_Path" / "Action Consistency"),
    )
    p.add_argument("--out_dir", type=str, default="Score_v2")

    p.add_argument("--llm_base_url", default=os.getenv("HAVE_LLM_BASE_URL", ""))
    p.add_argument("--llm_api_key", default=os.getenv("HAVE_LLM_API_KEY", ""))
    p.add_argument("--llm_model", default=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"))

    p.add_argument("--device", type=str, default=None)
    p.add_argument("--audio_sr", type=int, default=16000)

    p.add_argument("--target_fps", type=int, default=8)
    p.add_argument("--clip_secs", type=float, nargs="+", default=[1.0])
    p.add_argument("--delta_sec", type=float, default=2.0)
    p.add_argument("--stride_sec", type=float, default=0.25)
    p.add_argument("--max_windows", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--event_conf_th", type=float, default=0.35)

    return p.parse_args()


def main():
    args = parse_args()

    if not args.llm_base_url:
        raise ValueError("LLM base_url is empty (set HAVE_LLM_BASE_URL or --llm_base_url)")
    if not args.llm_api_key:
        raise ValueError("LLM api_key is empty (set HAVE_LLM_API_KEY or --llm_api_key)")

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    llm_cfg = LLMConfig(
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        model=args.llm_model,
        timeout_sec=120,
    )

    print("Loading ViCLIP model...")
    clip, tokenizer = load_viclip_from_dir()
    viclip = ViCLIPWrapper(clip, tokenizer, device=device)

    print("Loading WhisperX ASR model...")
    asr_model = load_whisperx_asr_from_dir()

    align_cache: Dict = {}
    print("Models loaded.\n")

    for txt_file in txt_files:
        if txt_file.name.startswith("score_"):
            continue

        print("=====================================")
        print(f"Processing list: {txt_file.name}")
        print("=====================================")

        video_lines = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [ln.strip() for ln in video_lines if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        model_stem = txt_file.stem
        lines = ["video,score,num_events,duration,video_path"]
        scores = []

        for vp in videos:
            stem = _safe_stem(Path(vp).name)
            print(f"\n[Processing] {vp}")
            try:
                result = pipeline_action_consistency(
                    video_path=vp,
                    viclip=viclip,
                    asr_model=asr_model,
                    align_cache=align_cache,
                    llm_cfg=llm_cfg,
                    device=device,
                    audio_sr=args.audio_sr,
                    asr_language=None,
                    delta=args.delta_sec,
                    conf_th=args.event_conf_th,
                    target_fps=args.target_fps,
                    clip_secs=tuple(args.clip_secs),
                    stride_sec=args.stride_sec,
                    max_windows=args.max_windows,
                    batch_size=args.batch_size,
                )

                if "error" in result:
                    error_msg = str(result["error"]).replace(",", ";")
                    lines.append(f"{stem},ERROR:{error_msg},,,{vp}")
                    print(f"  FAILED: {error_msg}")
                    continue

                score = float(result["metrics"]["mean_sim"])
                num_events = int(result["metrics"]["num_events"])
                dur = float(result["duration"])

                scores.append(score)
                lines.append(f"{stem},{score:.6f},{num_events},{dur:.3f},{vp}")

            except Exception as e:
                error_msg = str(e).replace(",", ";")
                lines.append(f"{stem},ERROR:{error_msg},,,{vp}")
                print(f"  EXCEPTION: {e}")

        lines.append("")
        if scores:
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.6f} (n={len(scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{model_stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nSaved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
