"""
Text reference generation for Condition Consistency.

HAVE's calc_text_*_consistency.py needs pre-prepared text JSON:
  - text_audio.json : [{"id", "shot_1", "shot_2"}, ...]
  - text_video.json : {"<id>": ["shot1_desc", "shot2_desc"], ...}
  - Json/<model>.json: [{"id","prompt","duration_type","video_file","segments":[...]}]

HAVE's bundled get_text.py generates from benchmark's id_prompt.csv and hardcodes writing to HAVE,
not applicable to arbitrary user input and violates "HAVE read-only". Here we change it: use LLM from each sample's
prompt to extract per-shot audio_text / video_text on-the-fly, write to Agent's own staging.

sample.id serves as the "id" in JSON here (downstream calc uses parse_video_id to take video filename's first segment,
we make video list filename in staging == sample.id, align the two).
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from Agent.core.llm_client import AGENT_ROOT, CONFIG, get_client
from Agent.registry.adapters import HAVE_ROOT
from Agent.tools.video_recognition import _parse_json_loose

_TEXT_EXTRACT_PROMPT = AGENT_ROOT / "core" / "prompts" / "text_extract.txt"
_STYLE_EXTRACT_PROMPT = AGENT_ROOT / "core" / "prompts" / "style_extract.txt"
_TIME_RE = re.compile(r"\[(\d+)-(\d+)s\]")
_COND = "Condition Consistency"


def _have_root() -> Path:
    cfg = CONFIG.get("have_root")
    return Path(cfg) if cfg else HAVE_ROOT


def _vid_key(video_path: str) -> str:
    """Match HAVE's parse_video_id: take the part before first '.' in stem."""
    stem = Path(video_path).stem
    i = stem.find(".")
    return stem[:i] if i != -1 else stem


def _video_duration(video_path: str) -> float | None:
    """Read actual duration (seconds) with ffprobe; return None on failure."""
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        return float(p.stdout.strip()) if p.returncode == 0 else None
    except Exception:
        return None


# ============================================================
# Pre-generated reference (benchmark paths): HAVE/Prompt/id_prompt.csv +
# manually pre-run text_audio.json / text_video.json
# ============================================================

@lru_cache(maxsize=1)
def _load_pregen_audio() -> dict[str, dict]:
    """{vid_key: {"shot_1","shot_2",...}}; return {} if file doesn't exist."""
    p = _have_root() / _COND / "Text-Audio Consistency" / "text_audio.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(it["id"]): it for it in data}
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _load_pregen_video() -> dict[str, list]:
    """{vid_key: [shot1_desc, shot2_desc, ...]}; return {} if file doesn't exist."""
    p = _have_root() / _COND / "Text-Video Consistency" / "text_video.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): v for k, v in data.items()}
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _load_pregen_style() -> dict[str, str]:
    """{vid_key: style_string}; return {} if file doesn't exist."""
    p = _have_root() / _COND / "Text-Video Style Consistency" / "text_video_style.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): v for k, v in data.items()}
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _load_id_prompt() -> dict[str, dict]:
    """HAVE/Prompt/id_prompt.csv → {vid_key: {"8s": prompt, "10s": prompt}}。"""
    p = _have_root() / "Prompt" / "id_prompt.csv"
    if not p.exists():
        return {}
    result: dict[str, dict] = {}
    try:
        with open(p, encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) < 3:
                    continue
                result[row[0].strip()] = {"8s": row[1].strip(), "10s": row[2].strip()}
    except Exception:
        return {}
    return result


def _pregen_shots(vid_key: str) -> list[dict] | None:
    """If this id is in pre-generated json, return [{"audio_text","video_text"}, ...]; else None.

    Benchmark data: 8s/10s columns have same text (only time marks differ), so text doesn't care about duration,
    directly use pre-run results. Time segments are selected by build_text_jsons based on actual duration.
    """
    audio = _load_pregen_audio()
    video = _load_pregen_video()
    if vid_key not in audio and vid_key not in video:
        return None
    a = audio.get(vid_key, {})
    v = video.get(vid_key, [])
    audio_texts = [a.get("shot_1", ""), a.get("shot_2", "")]
    n = max(len(v), len([t for t in audio_texts if t]) or 1)
    out = []
    for i in range(n):
        out.append({
            "audio_text": audio_texts[i] if i < len(audio_texts) else "",
            "video_text": v[i] if i < len(v) else "",
        })
    return out


def pregen_shots_for_video(video_path: str) -> list[dict] | None:
    """Derive vid_key from video filename, return pre-generated per-shot text; None if no pre-gen."""
    return _pregen_shots(_vid_key(video_path))


def pregen_style_for_video(video_path: str) -> str | None:
    """Derive vid_key from video filename, return pre-generated style string; None if no pre-gen."""
    style = _load_pregen_style().get(_vid_key(video_path))
    return style if style else None


async def extract_style_text(prompt: str) -> str:
    """Call LLM to extract visual style phrases from prompt; return empty string if no style cues."""
    system = _STYLE_EXTRACT_PROMPT.read_text(encoding="utf-8")
    client = get_client()
    resp = await client.chat.completions.create(
        model=CONFIG["qwen_plus_model"],
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    parsed = _parse_json_loose(resp.choices[0].message.content or "")
    style = (parsed or {}).get("style") if parsed else None
    return (style or "").strip() if isinstance(style, str) else ""


def build_style_json(samples_style: dict[str, str]) -> dict[str, str]:
    """
    samples_style: {sample_id: style_text} (value is already-extracted style phrases).

    Return {vid_key: style_text}, format matches HAVE's text_video_style.json.
    key must derive from real video filename (parse_video_id), align with downstream calc.
    Note: here samples_style's key is already vid_key (passed by caller based on video filename).
    """
    return {k: v for k, v in samples_style.items() if v}



def _count_shots(prompt: str) -> int:
    """Estimate shot count from prompt: prefer counting time-segment marks, then 'Shot N', default 1."""
    segs = _TIME_RE.findall(prompt)
    if segs:
        return len(segs)
    shots = re.findall(r"[Ss]hot\s*(\d+)", prompt)
    if shots:
        return max(int(s) for s in shots)
    return 1


def _time_segments(prompt: str, n_shots: int) -> list[tuple[int, int]]:
    """Take [a-b]s time segments from prompt; if none, split evenly by 10s."""
    segs = [(int(a), int(b)) for a, b in _TIME_RE.findall(prompt)]
    if len(segs) == n_shots:
        return segs
    step = 10 // max(1, n_shots)
    return [(i * step, (i + 1) * step) for i in range(n_shots)]


async def extract_shot_texts(prompt: str) -> list[dict]:
    """Call LLM, return [{"audio_text","video_text"}, ...] (length == shot count)."""
    n = _count_shots(prompt)
    template = _TEXT_EXTRACT_PROMPT.read_text(encoding="utf-8")
    system = template.replace("{n_shots}", str(n))
    client = get_client()
    resp = await client.chat.completions.create(
        model=CONFIG["qwen_plus_model"],
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    parsed = _parse_json_loose(resp.choices[0].message.content or "")
    shots = (parsed or {}).get("shots") if parsed else None
    if not isinstance(shots, list) or not shots:
        # Fallback: entire prompt as single shot
        return [{"audio_text": "", "video_text": prompt.strip()}]
    # Normalize to n
    out = []
    for i in range(n):
        s = shots[i] if i < len(shots) else {}
        out.append({
            "audio_text": (s.get("audio_text") or "").strip(),
            "video_text": (s.get("video_text") or "").strip(),
        })
    return out


def _duration_type(video_path: str) -> str:
    """Actual duration → '8s' (<9s) / '10s' (>=9s); default '10s' on probe failure."""
    dur = _video_duration(video_path)
    if dur is None:
        return "10s"
    return "8s" if dur < 9.0 else "10s"


def _timing_prompt(vid_key: str, dur_type: str, fallback_prompt: str) -> str:
    """Get prompt for parsing time segments: prefer CSV column matching duration, else fall back to input prompt.

    Benchmark data: 8s/10s columns differ in time marks ([0-4s][4-8s] vs [0-5s][5-10s]),
    must select column by actual duration, else text_av's seg_iou/duration weighting shifts systematically.
    """
    col = _load_id_prompt().get(vid_key)
    if col and col.get(dur_type):
        return col[dur_type]
    return fallback_prompt


def build_text_jsons(samples_shots: dict[str, dict]) -> tuple[list, dict, list]:
    """
    samples_shots: {sample_id: {"prompt": str, "shots": [...], "video_path": str}}

    Return three contents, formats match HAVE's text_audio.json / text_video.json /
    Json/<model>.json。

    Key: HAVE's calc scripts use parse_video_id(basename) = filename's first segment as text_audio /
    text_video's key, use full basename as text_av's video_file. So here, key
    must derive from real video filename, not sample_id.

    Time segments: probe video's actual duration with ffprobe to choose 8s/10s column (benchmark columns differ in time marks),
    assemble segments' start/end and duration_type accordingly.
    """
    from pathlib import Path

    text_audio_list = []
    text_video_map: dict[str, list[str]] = {}
    text_av_records = []

    for sid, info in samples_shots.items():
        shots = info["shots"]
        prompt = info["prompt"]
        video_path = info["video_path"]
        basename = Path(video_path).name                   # 1.Sora_2.mp4
        stem = Path(video_path).stem                        # 1.Sora_2
        vid_key = stem.split(".", 1)[0] if "." in stem else stem  # parse_video_id → 1

        # text_audio: shot_1 / shot_2,key = parse_video_id
        text_audio_list.append({
            "id": vid_key,
            "shot_1": shots[0]["audio_text"] if len(shots) > 0 else "",
            "shot_2": shots[1]["audio_text"] if len(shots) > 1 else "",
        })
        # text_video: [shot1_video, ...],key = parse_video_id
        text_video_map[vid_key] = [s["video_text"] for s in shots]

        # text_av: select column by actual duration, get time segments
        dur_type = _duration_type(video_path)
        timing_prompt = _timing_prompt(vid_key, dur_type, prompt)
        segs = _time_segments(timing_prompt, len(shots))
        text_av_records.append({
            "id": vid_key,
            "prompt": timing_prompt,
            "duration_type": dur_type,
            "video_file": basename,
            "segments": [
                {
                    "shot": i + 1,
                    "start": segs[i][0],
                    "end": segs[i][1],
                    "audio_text": shots[i]["audio_text"],
                    "video_text": shots[i]["video_text"],
                }
                for i in range(len(shots))
            ],
        })
    return text_audio_list, text_video_map, text_av_records
