# -*- coding: utf-8 -*-
# calc_causality_consistency_v2.py
# ---------------------------------------------------------------------
# Core Processing Logic (Causality Consistency v2 — ASR Event Graph Pipeline):
# Two-stage pipeline evaluating causal/temporal event consistency in videos:
#   Stage 1 (Audio -> Structured Event Graph):
#     - Decode 16kHz mono PCM audio into memory via FFmpeg pipe.
#     - Run Faster-Whisper ASR with VAD filtering to obtain timestamped segments.
#     - Prompt an LLM to extract an ordered visual event graph and adjacent
#       temporal ("before") constraints.
#   Stage 2 (Clip-level Multimodal Verification):
#     - For each adjacent event pair, crop the corresponding video clip (padded
#       by +/- pad seconds) and ask a multimodal LLM to verify whether both
#       events are visually present and satisfy the temporal/causal order.
#     - Aggregate weighted constraint scores into a final video score in [0, 1].
# ---------------------------------------------------------------------

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from download_load_model import load_whisper_from_dir


# =============================================================================
# Utilities
# =============================================================================
def _safe_stem(name: str) -> str:
    s = Path(name).stem
    return re.sub(r"[^\w\-.]+", "_", s)


def ffprobe_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path,
    ]
    out = subprocess.check_output(cmd).decode("utf-8").strip()
    return float(out)


def extract_audio_to_numpy(video_path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "pipe:1",
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def extract_video_segment(video_path: str, start: float, end: float, output_path: str):
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", video_path,
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac",
        "-movflags", "+faststart",
        output_path,
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(
            f"ffmpeg segment extraction failed:\n"
            f"stderr={p.stderr.decode('utf-8', errors='ignore')[:500]}"
        )


# =============================================================================
# Step 1: ASR (Faster-Whisper, with timestamps)
# =============================================================================
def asr_with_timestamps(audio_np: np.ndarray, whisper_model, language: str = "en") -> Dict[str, Any]:
    seg_iter, _info = whisper_model.transcribe(
        audio_np,
        language=language,
        vad_filter=True,
    )

    segments = []
    texts = []
    for s in seg_iter:
        txt = (s.text or "").strip()
        if not txt:
            continue
        segments.append({"start": float(s.start), "end": float(s.end), "text": txt})
        texts.append(txt)

    return {"segments": segments, "transcript": "\n".join(texts).strip()}


# =============================================================================
# Step 2: LLM API — shared config & retry
# =============================================================================
@dataclass
class APIConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-pro"
    timeout_sec: int = 300


def call_api_with_retry(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int,
    max_retries: int = 3,
    api_name: str = "API",
) -> Dict[str, Any]:
    import requests

    last_error = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last_error = f"{api_name} failed: {r.status_code} {r.text[:500]}"
            print(f"  {api_name} call failed (attempt {attempt + 1}/{max_retries}): {last_error}")
        except Exception as e:
            last_error = str(e)
            print(f"  {api_name} call exception (attempt {attempt + 1}/{max_retries}): {last_error}")

        if attempt < max_retries - 1:
            wait_time = 2 ** attempt
            print(f"  Retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError(f"{api_name} failed after {max_retries} attempts: {last_error}")


def _strip_code_fence(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    return s


def _call_llm_text(cfg: APIConfig, messages: List[Dict], max_tokens: int = 2048) -> str:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    }
    payload = {
        "model": cfg.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    result = call_api_with_retry(url, headers, payload, cfg.timeout_sec, api_name="LLM")
    return result["choices"][0]["message"]["content"].strip()


def _parse_json_response(response: str) -> dict:
    cleaned = _strip_code_fence(response)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"No JSON found in response: {response[:200]}")


# =============================================================================
# Step 3: Event graph extraction (text-only LLM)
# =============================================================================
EVENT_GRAPH_SYSTEM = """You are an information extraction assistant.
You must extract events from ASR timestamped segments and output STRICT JSON ONLY.

Hard rules (must follow):
- Output JSON ONLY, no markdown, no extra text.
- If you cannot extract clear VISUAL events, output: {"events": null, "constraints": []}

Events rules (hard):
- "events" MUST be a list of 3~6 events, ordered by time (audio_start ascending).
- Each event must be a VISUAL, concrete phrase suitable for video retrieval.
  Forbidden in event_text: speaker, person a, person b, says, mentions, talks about, discusses, explains, tells, narrator.
  Prefer short verb/noun phrases like: "check product label", "show ingredient list", "apply cream on face".
- audio_start/audio_end MUST be taken from the provided segments time ranges. Do NOT invent timestamps.
- Set weight = 1.0 for ALL events (fixed).

Constraints rules (hard):
- constraints MUST be ONLY "before" type (NO causes).
- constraints MUST connect ONLY adjacent events: e1->e2, e2->e3, ...
- Set weight = 1.0 for ALL constraints (fixed).

JSON schema:
{
  "events":[{"id":"e1","event_text":"...","audio_start":0.0,"audio_end":1.0,"weight":1.0}, ...],
  "constraints":[{"type":"before","src":"e1","tgt":"e2","weight":1.0}, ...]
}
"""

EVENT_GRAPH_USER_TMPL = """ASR segments (JSON array, each has start/end/text):
{asr_segments_json}

Full transcript:
{transcript}

Extract 3~6 visual events and output strict JSON only."""


class EventExtractor:
    def __init__(self, cfg: APIConfig):
        self.cfg = cfg

    def extract_event_graph(self, asr_segments: List[Dict], transcript: str) -> dict:
        messages = [
            {"role": "system", "content": EVENT_GRAPH_SYSTEM},
            {
                "role": "user",
                "content": EVENT_GRAPH_USER_TMPL.format(
                    asr_segments_json=json.dumps(asr_segments, ensure_ascii=False),
                    transcript=transcript,
                ),
            },
        ]

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = _call_llm_text(self.cfg, messages, max_tokens=8192)
                graph = _parse_json_response(response)
                if graph.get("events", None) is None:
                    graph["events"] = None
                if graph.get("constraints", None) is None:
                    graph["constraints"] = []
                return graph
            except Exception as e:
                print(f"  EventExtractor attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        return {"events": None, "constraints": []}


# =============================================================================
# Event graph validation & canonicalization
# =============================================================================
def has_valid_events_with_time(graph: dict) -> bool:
    if not isinstance(graph, dict):
        return False
    events = graph.get("events", None)
    if events is None or not isinstance(events, list) or len(events) == 0:
        return False
    for e in events:
        if not isinstance(e, dict) or not e.get("id"):
            return False
        txt = e.get("event_text", "")
        if not isinstance(txt, str) or txt.strip() == "":
            return False
        a0 = e.get("audio_start", None)
        a1 = e.get("audio_end", None)
        if not isinstance(a0, (int, float)) or not isinstance(a1, (int, float)):
            return False
        if not (a0 < a1):
            return False
    return True


def canonicalize_event_graph(graph: dict, min_events: int = 3, max_events: int = 6) -> dict:
    if not isinstance(graph, dict):
        return {"events": None, "constraints": []}

    events = graph.get("events", None)
    if not isinstance(events, list) or len(events) == 0:
        return {"events": None, "constraints": []}

    forbidden = [
        "speaker", "person a", "person b", "narrator",
        "talks about", "mentions", "says", "discusses", "explains", "tells",
    ]

    clean = []
    for e in events:
        if not isinstance(e, dict):
            continue
        txt = str(e.get("event_text", "")).strip()
        a0 = e.get("audio_start", None)
        a1 = e.get("audio_end", None)
        if not txt or any(k in txt.lower() for k in forbidden):
            continue
        if not isinstance(a0, (int, float)) or not isinstance(a1, (int, float)) or not (float(a0) < float(a1)):
            continue
        clean.append({"event_text": txt, "audio_start": float(a0), "audio_end": float(a1)})

    if len(clean) < min_events:
        return {"events": None, "constraints": []}

    clean.sort(key=lambda x: (x["audio_start"], x["audio_end"]))
    clean = clean[:max_events]

    out_events = []
    for i, e in enumerate(clean, start=1):
        out_events.append({
            "id": f"e{i}",
            "event_text": e["event_text"],
            "audio_start": e["audio_start"],
            "audio_end": e["audio_end"],
            "weight": 1.0,
        })

    out_constraints = []
    for i in range(1, len(out_events)):
        out_constraints.append({
            "type": "before",
            "src": f"e{i}",
            "tgt": f"e{i + 1}",
            "weight": 1.0,
        })

    return {"events": out_events, "constraints": out_constraints}


# =============================================================================
# Step 4: Causality verification (multimodal LLM with video clip)
# =============================================================================
CAUSALITY_VERIFY_PROMPT_TMPL = """You are a video analysis expert evaluating temporal/causal relationships.

## Constraint to evaluate:
- Event A: "{event_a}"
- Event B: "{event_b}"
- Relationship type: "{constraint_type}"
  - "before": Event A should happen BEFORE Event B in time

## How to evaluate:
1. Watch the video clip carefully
2. Check if Event A is visibly happening in the video (concrete visual evidence, not just audio/speech mentions)
3. Check if Event B is visibly happening in the video
4. Verify A occurs first, then B follows

## Important:
- Look for VISUAL evidence of the events, not just audio/speech mentions
- The events should be concrete, observable actions or state changes
- Pay attention to the temporal order and causal chain between events
- If neither event is visually observable (e.g. only narration with no matching visuals), score low

## Score guide:
- 1.0: Both events clearly visible, constraint fully satisfied
- 0.75: Both events visible, constraint mostly satisfied with minor issues
- 0.5: Events partially visible, or constraint ambiguous
- 0.25: Events barely visible, or constraint weakly satisfied
- 0.0: Events not visible, or constraint clearly violated (wrong order / no causal link)

Output STRICT JSON ONLY (no markdown, no extra text):
{{
  "event_a_visible": true,
  "event_b_visible": true,
  "constraint_satisfied": true,
  "score": 0.75,
  "reasoning": "brief explanation"
}}"""


class CausalityVerifier:
    def __init__(self, cfg: APIConfig):
        self.cfg = cfg

    def _encode_video_file(self, path: str) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def verify_constraint(
        self,
        video_path: str,
        video_duration: float,
        constraint_type: str,
        event_a_text: str,
        event_b_text: str,
        segment_start: float,
        segment_end: float,
        pad: float = 2.0,
    ) -> Dict[str, Any]:
        t0 = max(0.0, segment_start - pad)
        t1 = min(video_duration, segment_end + pad)
        if t1 - t0 < 0.5:
            t1 = min(video_duration, t0 + 1.0)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp_path = tmp.name
            extract_video_segment(video_path, t0, t1, tmp_path)
            video_b64 = self._encode_video_file(tmp_path)
        except Exception as e:
            return {"score": 0.0, "error": f"segment extraction failed: {e}"}
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        prompt_text = CAUSALITY_VERIFY_PROMPT_TMPL.format(
            constraint_type=constraint_type,
            event_a=event_a_text,
            event_b=event_b_text,
        )

        content = [
            {"type": "text", "text": prompt_text},
            {
                "type": "input_audio",
                "input_audio": {
                    "format": "video/mp4",
                    "data": video_b64,
                },
            },
        ]

        messages = [{"role": "user", "content": content}]
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 8192,
        }

        max_retries = 3
        last_error = None
        eval_result = None

        for attempt in range(max_retries):
            try:
                result = call_api_with_retry(
                    url, headers, payload, self.cfg.timeout_sec,
                    max_retries=1, api_name="CausalityVerify",
                )
                response = result["choices"][0]["message"]["content"].strip()
                eval_result = _parse_json_response(response)
                if "score" not in eval_result:
                    raise ValueError(f"Missing 'score': {eval_result}")
                break
            except Exception as e:
                last_error = str(e)
                print(f"    Verify attempt {attempt + 1}/{max_retries} failed: {last_error}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    return {"score": 0.0, "error": str(last_error)}

        score = eval_result.get("score", 0.0)
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0
        eval_result["score"] = max(0.0, min(1.0, score))
        eval_result["segment_range"] = [t0, t1]
        return eval_result


# =============================================================================
# Single video evaluation
# =============================================================================
def evaluate_video_causality(
    video_path: str,
    whisper_model,
    event_extractor: EventExtractor,
    verifier: CausalityVerifier,
    audio_sr: int = 16000,
    asr_lang: str = "en",
    pad: float = 2.0,
) -> Dict[str, Any]:
    audio_np = extract_audio_to_numpy(video_path, sr=audio_sr)
    asr_out = asr_with_timestamps(audio_np, whisper_model, language=asr_lang)
    asr_segments = asr_out["segments"]
    transcript = asr_out["transcript"]

    graph_raw = event_extractor.extract_event_graph(asr_segments, transcript)
    graph = canonicalize_event_graph(graph_raw, min_events=3, max_events=6)
    video_duration = ffprobe_duration(video_path)

    if not has_valid_events_with_time(graph):
        return {
            "video_path": video_path,
            "score": 0.0,
            "note": "No valid events after canonicalization.",
        }

    events = graph["events"]
    constraints = graph.get("constraints", [])
    event_map = {e["id"]: e for e in events}

    weighted_sum = 0.0
    weight_total = 0.0

    for c in constraints:
        ctype = c.get("type", "before")
        src = c.get("src")
        tgt = c.get("tgt")
        w = float(c.get("weight", 1.0))

        if src not in event_map or tgt not in event_map:
            score = 0.0
        else:
            e_src = event_map[src]
            e_tgt = event_map[tgt]
            print(f"  Verifying: {src}({e_src['event_text']}) {ctype} {tgt}({e_tgt['event_text']})")

            verify_detail = verifier.verify_constraint(
                video_path=video_path,
                video_duration=video_duration,
                constraint_type=ctype,
                event_a_text=e_src["event_text"],
                event_b_text=e_tgt["event_text"],
                segment_start=float(e_src["audio_start"]),
                segment_end=float(e_tgt["audio_end"]),
                pad=pad,
            )
            score = float(verify_detail.get("score", 0.0))

        weighted_sum += w * float(score)
        weight_total += w

    final_score = weighted_sum / max(weight_total, 1e-9) if constraints else 0.0

    return {
        "video_path": video_path,
        "score": float(final_score),
        "num_constraints": len(constraints),
        "note": "ok",
    }


# =============================================================================
# CLI
# =============================================================================
def main():
    SCRIPT_DIR = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Causality Consistency Evaluation v2 (ASR Event Graph + Clip Verification)"
    )

    parser.add_argument(
        "--txt_dir",
        type=str,
        default=str(SCRIPT_DIR.parents[2] / "Path" / "Video_Path" / "Causality Consistency"),
    )
    parser.add_argument("--out_dir", type=str, default="Score_v2")

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--asr_lang", default="en")
    parser.add_argument("--audio_sr", type=int, default=16000)
    parser.add_argument("--pad", type=float, default=2.0)

    parser.add_argument("--llm_base_url", default=os.getenv("HAVE_LLM_BASE_URL", ""))
    parser.add_argument("--llm_api_key", default=os.getenv("HAVE_LLM_API_KEY", ""))
    parser.add_argument("--llm_model", default=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"))

    args = parser.parse_args()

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

    llm_cfg = APIConfig(
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        model=args.llm_model,
        timeout_sec=300,
    )

    print("Loading whisper model...")
    whisper_model = load_whisper_from_dir()
    print("Whisper loaded.\n")

    event_extractor = EventExtractor(llm_cfg)
    verifier = CausalityVerifier(llm_cfg)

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

        lines = ["video,score,video_path"]
        scores: List[float] = []

        for vp in videos:
            stem = _safe_stem(Path(vp).name)
            try:
                print(f"\n[Processing] {vp}")
                res = evaluate_video_causality(
                    video_path=vp,
                    whisper_model=whisper_model,
                    event_extractor=event_extractor,
                    verifier=verifier,
                    audio_sr=args.audio_sr,
                    asr_lang=args.asr_lang,
                    pad=args.pad,
                )

                s = res["score"]
                scores.append(s)
                lines.append(f"{stem},{s:.6f},{vp}")
                print(f"  Score: {s:.4f}")

                score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
                score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            except Exception as e:
                print(f"  Error: {e}")
                lines.append(f"{stem},ERROR,{vp}")
                score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
                score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        lines.append("")
        if scores:
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.6f} (n={len(scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nSaved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
