"""
Script execution — for a single dimension, batch-feed selected samples
to HAVE's calc_*.py and parse back {sample_id: score}. HAVE directory is read-only throughout.

Execution steps (one subprocess per dimension, HAVE script loops over videos internally):
  1. In staging/<dim>/:
       lists/batch.txt   — absolute path list of selected videos (one per line)
       videos/           — symlinks pointing to these videos (for get_shot use)
  2. Run preprocessing (per adapter.preprocess order):
       shot        → get_shot.py generates staging/<dim>/shot/batch.txt
       text_*      → generates text_audio.json / text_video.json / Json/<model>.json
  3. Assemble command: python <script> <input_flag> {txt_dir} --out_dir {raw_dir}
              + adapter.extra_args (fill placeholders) + llm credentials (if llm_cli)
  4. subprocess (cwd = HAVE/<adapter.cwd>), stdout/stderr → logs/<dim>.log
  5. Parse raw/<dim>/score_batch.txt score_column → {video_stem: score}
     → map back to sample_id by video_stem

Never write to HAVE directory: --out_dir, shot/json all point to runs/ dir; use symlinks for videos.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from Agent.core.llm_client import CONFIG
from Agent.core.state import RunContext
from Agent.registry.adapters import (
    ADAPTERS,
    HAVE_ROOT,
    Adapter,
    parse_csv_score,
)

LIST_NAME = "batch"   # staging list filename → output score_batch.txt


def _have_python() -> str:
    return CONFIG.get("have_python") or sys.executable


def _have_root() -> Path:
    cfg = CONFIG.get("have_root")
    return Path(cfg) if cfg else HAVE_ROOT


def _stem_to_id(items: list[dict]) -> dict[str, str]:
    """{video file stem: sample_id}, used to map script output (keyed by stem) back to sample."""
    return {Path(it["video_path"]).stem: it["sample_id"] for it in items}


# ============================================================
# Staging preparation
# ============================================================

def _prepare_list_and_links(staging: Path, items: list[dict]) -> tuple[Path, Path]:
    """
    Generate:
      staging/lists/batch.txt   one video absolute path per line
      staging/videos/<name>     symlinks → real videos (for get_shot directory scan)
    Return (txt_dir=staging/lists, video_link_dir=staging/videos).
    """
    list_dir = staging / "lists"
    link_dir = staging / "videos"
    list_dir.mkdir(parents=True, exist_ok=True)
    link_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    for it in items:
        vp = Path(it["video_path"]).resolve()
        lines.append(str(vp))
        link = link_dir / vp.name
        if not link.exists():
            try:
                link.symlink_to(vp)
            except FileExistsError:
                pass
    (list_dir / f"{LIST_NAME}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_dir, link_dir


def _run_get_shot(staging: Path, link_dir: Path, list_dir: Path,
                  log) -> Path:
    """
    Run get_shot.py from repo root to generate shot list to staging/shot/<LIST_NAME>.txt.
    get_shot uses --video_dir to scan directory, --video_path_root to find list txt, mirrors to
    --shot_path_root. We point all three to staging, output goes to Agent's own directory.
    """
    shot_root = staging / "shot_root"          # mirror video_path_root structure
    shot_root.mkdir(parents=True, exist_ok=True)
    get_shot = _have_root() / "get_shot.py"
    cmd = [
        _have_python(), str(get_shot),
        "--video_dir", str(link_dir),
        "--video_path_root", str(list_dir),
        "--shot_path_root", str(shot_root),
    ]
    log.write(f"\n[preprocess get_shot] {' '.join(cmd)}\n")
    log.flush()
    subprocess.run(cmd, cwd=str(get_shot.parent), stdout=log, stderr=log,
                   check=True, timeout=CONFIG.get("script_timeout_sec", 3600))
    # get_shot mirrored output: shot_root/<LIST_NAME>.txt
    produced = shot_root / f"{LIST_NAME}.txt"
    shot_dir = staging / "shot"
    shot_dir.mkdir(parents=True, exist_ok=True)
    target = shot_dir / f"{LIST_NAME}.txt"
    if produced.exists():
        target.write_text(produced.read_text(encoding="utf-8"), encoding="utf-8")
    return shot_dir


async def _prepare_text_refs(staging: Path, items: list[dict],
                             adapter: Adapter) -> dict[str, Path]:
    """
    Generate text JSON for Condition Consistency dimensions. Return paths needed to fill placeholders:
      {"text_json": <text_audio.json | text_video.json>, "json_dir": <Json/>,
       "text_style_json": <text_video_style.json>}
    """
    from Agent.tools.text_reference import (
        build_style_json, build_text_jsons, extract_shot_texts,
        extract_style_text, pregen_shots_for_video, pregen_style_for_video,
        _vid_key,
    )

    out: dict[str, Path] = {}

    # ---- Text-Video Style: only need {vid_key: style_string} ----
    if adapter.needs_text_video_style:
        style_map: dict[str, str] = {}
        for it in items:
            style = pregen_style_for_video(it["video_path"])
            if style is None:
                style = await extract_style_text(it["prompt"])
            style_map[_vid_key(it["video_path"])] = style
        p = staging / "text_video_style.json"
        p.write_text(
            json.dumps(build_style_json(style_map), ensure_ascii=False, indent=2),
            encoding="utf-8")
        out["text_style_json"] = p

    # For style dimension only, no per-shot text needed, return early
    if not (adapter.needs_text_audio or adapter.needs_text_video
            or adapter.needs_text_av_json):
        return out

    # For each sample, get per-shot text: prefer pre-generated text_audio/text_video.json
    # (pre-extracted reference data, higher quality), fall back to LLM on-the-fly extraction (any input) if missing.
    samples_shots: dict[str, dict] = {}
    for it in items:
        shots = pregen_shots_for_video(it["video_path"])
        if shots is None:
            shots = await extract_shot_texts(it["prompt"])
        samples_shots[it["sample_id"]] = {
            "prompt": it["prompt"],
            "shots": shots,
            "video_path": it["video_path"],
        }
    ta_list, tv_map, av_records = build_text_jsons(samples_shots)

    if adapter.needs_text_audio:
        p = staging / "text_audio.json"
        p.write_text(json.dumps(ta_list, ensure_ascii=False, indent=2), encoding="utf-8")
        out["text_audio_json"] = p
    if adapter.needs_text_video:
        p = staging / "text_video.json"
        p.write_text(json.dumps(tv_map, ensure_ascii=False, indent=2), encoding="utf-8")
        out["text_video_json"] = p
    if adapter.needs_text_av_json:
        json_dir = staging / "Json"
        json_dir.mkdir(parents=True, exist_ok=True)
        # text_av's calc reads per <model>.json, model == list stem == LIST_NAME
        (json_dir / f"{LIST_NAME}.json").write_text(
            json.dumps(av_records, ensure_ascii=False, indent=2), encoding="utf-8")
        out["json_dir"] = json_dir
    return out


# ============================================================
# Credentials
# ============================================================

def _clean_env_val(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if v.startswith("your_") and v.endswith("_here"):
        return ""
    return v


def _llm_cli_flags() -> list[str]:
    """Read HAVE_LLM_* from env, if present assemble into --llm_* flags (override script defaults); omit if empty/placeholder."""
    flags: list[str] = []
    key = _clean_env_val("HAVE_LLM_API_KEY")
    base = _clean_env_val("HAVE_LLM_BASE_URL")
    model = _clean_env_val("HAVE_LLM_MODEL")
    if key:
        flags += ["--llm_api_key", key]
    if base:
        flags += ["--llm_base_url", base]
    if model:
        flags += ["--llm_model", model]
    return flags


# ============================================================
# Main execution function
# ============================================================

async def script_execution(
    dim: str,
    items: list[dict],
    run_ctx: RunContext,
    variant: str | None = None,
) -> dict:
    """
    For dimension dim, execute evaluation on selected samples using the chosen variant.

    items: [{"sample_id": str, "video_path": str, "prompt": str, "image_ref": str|None}]
    variant: optional version key (e.g. "v1" / "v2") for dual-version dimensions.

    Returns: {
      "dim": dim, "variant": str, "status": "ok"|"error"|"not_implemented"|"empty",
      "scores": {sample_id: float}, "raw_scores": {sample_id: float},
      "duration_sec": float, "error": str|None,
    }
    """
    t0 = time.monotonic()
    adapter = ADAPTERS.get(dim)
    if adapter is None:
        return _result(dim, "error", error=f"unknown dim: {dim}", t0=t0)
    if adapter.status == "NOT_IMPLEMENTED":
        return _result(dim, "not_implemented", t0=t0)

    try:
        vspec = adapter.variant(variant)
        chosen_variant = variant or adapter.default_variant
    except KeyError as e:
        return _result(dim, "error", variant=variant, error=str(e), t0=t0)

    if not items:
        return _result(dim, "empty", variant=chosen_variant, t0=t0)

    staging = run_ctx.staging(dim)
    raw_dir = run_ctx.raw(dim)
    log_path = run_ctx.log_path(dim)

    try:
        with open(log_path, "w", encoding="utf-8") as log:
            list_dir, link_dir = _prepare_list_and_links(staging, items)

            # ---- Placeholder dict ----
            ph: dict[str, str] = {
                "txt_dir": str(list_dir),
                "out_dir": str(raw_dir),
                "inter_dir": str(staging / "intermediate"),
            }

            # ---- preprocess ----
            if "shot" in adapter.preprocess:
                shot_dir = _run_get_shot(staging, link_dir, list_dir, log)
                ph["shot_dir"] = str(shot_dir)
            if any(k.startswith("text") for k in adapter.preprocess):
                refs = await _prepare_text_refs(staging, items, adapter)
                if "text_audio_json" in refs:
                    ph["text_json"] = str(refs["text_audio_json"])
                if "text_video_json" in refs:
                    # text_video dimension's placeholder also called text_json
                    ph["text_json"] = str(refs["text_video_json"])
                if "json_dir" in refs:
                    ph["json_dir"] = str(refs["json_dir"])
                if "text_style_json" in refs:
                    ph["text_style_json"] = str(refs["text_style_json"])

            # ---- Assemble command ----
            script_path = _have_root() / adapter.cwd / vspec.script
            cmd = [
                _have_python(), str(script_path),
                adapter.input_flag, ph["txt_dir"],
                "--out_dir", ph["out_dir"],
            ]
            for a in (adapter.extra_args + vspec.extra_args):
                cmd.append(a.format(**ph) if "{" in a else a)
            if adapter.credential_mode == "llm_cli":
                cmd += _llm_cli_flags()

            log.write(f"[script_execution dim={dim} variant={chosen_variant}]\n")
            log.write(f"cwd={_have_root() / adapter.cwd}\ncmd={' '.join(cmd)}\n\n")
            log.flush()

            subprocess.run(
                cmd, cwd=str(_have_root() / adapter.cwd),
                stdout=log, stderr=log, check=True,
                timeout=CONFIG.get("script_timeout_sec", 3600),
            )

        # ---- Parse output ----
        artifact = raw_dir / f"score_{LIST_NAME}.txt"
        by_stem = parse_csv_score(
            artifact,
            id_column=vspec.id_column,
            score_column=vspec.score_column,
            filter_neg_one=adapter.filter_neg_one,
        )
        stem2id = _stem_to_id(items)
        scores = {stem2id[stem]: sc for stem, sc in by_stem.items() if stem in stem2id}
        return _result(
            dim,
            "ok",
            variant=chosen_variant,
            scores=scores,
            stem_to_id=stem2id,
            t0=t0,
        )

    except subprocess.TimeoutExpired:
        return _result(dim, "error", variant=chosen_variant, error="timeout", t0=t0)
    except subprocess.CalledProcessError as e:
        return _result(dim, "error", variant=chosen_variant,
                       error=f"script exit {e.returncode}; see {log_path}", t0=t0)
    except Exception as e:
        return _result(dim, "error", variant=chosen_variant,
                       error=f"{type(e).__name__}: {e}", t0=t0)


def _result(dim, status, *, variant=None, scores=None, stem_to_id=None, error=None, t0=None) -> dict:
    raw = dict(scores or {})
    return {
        "dim": dim,
        "variant": variant or "default",
        "status": status,
        "scores": dict(raw),
        "raw_scores": raw,
        "stem_to_id": stem_to_id or {},
        "duration_sec": round(time.monotonic() - t0, 2) if t0 else 0.0,
        "error": error,
    }



