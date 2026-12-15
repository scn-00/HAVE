"""
Adapter registry — register the 25 evaluation dimensions of the HAVE repository
(one calc_*.py per dimension) as "data" (paths / commands / parsing methods)
for table-driven execution by tools/script_execution.py.

Design principles: HAVE directory is read-only throughout. All script interfaces
follow a unified pattern:
  - Input: a directory containing video list `<model>.txt` files (parameter name
    usually --txt_dir, subject uses --video_dir with identical semantics),
    one video absolute path per line.
  - Output: --out_dir (supports absolute paths → can point to Agent's runs/ dir),
    produces score_<stem>.txt in CSV format with header row and optional
    ALL_VIDEOS_* summary rows at the end.
  - Score column: varies per script (see each Adapter's score_column).



Credentials: LLM/VLM script keys are all hardcoded argparse defaults in HAVE,
overrideable by --llm_base_url/--llm_api_key/--llm_model. For Adapters with
credential_mode="llm_cli", script_execution appends these three flags to the
command; values are read from .env (HAVE_LLM_API_KEY / HAVE_LLM_BASE_URL /
HAVE_LLM_MODEL); omitted if empty (uses script defaults).

Placeholders (filled by script_execution before execution):
  {txt_dir}   →  directory in staging/ holding <model>.txt files
  {out_dir}   →  runs/<ts>/raw/<dim>/  (scripts write score_<model>.txt here)
  {shot_dir}  →  shot list directory in staging/  (multi_shot / av_plausibility / text_av)
  {json_dir}  →  Json/ directory in staging/ for text_av
  {text_json} →  text_audio.json / text_video.json in staging/
  {text_style_json} →  text_video_style.json in staging/
  {inter_dir} →  intermediate product directory in staging/  (lip_synchronization)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# Repo root: .../.../HAVE/code → HAVE code root is code/HAVE
REPO_ROOT = Path(__file__).resolve().parents[2]
HAVE_ROOT = REPO_ROOT / "HAVE"


# ============================================================
# CSV score parser
# ============================================================

def parse_csv_score(
    artifact_path: str | Path,
    *,
    id_column: str = "video",
    score_column: str = "score",
) -> dict[str, float]:
    """
    Parse HAVE script output score_<model>.txt.

    Format: header row, then one sample per row; may have ALL_VIDEOS_* summary rows,
    empty lines, or ERROR rows at the end. Returns {video_id: score}; invalid rows skipped.
    """
    out: dict[str, float] = {}
    p = Path(artifact_path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            vid = (row.get(id_column) or "").strip()
            if not vid or vid.startswith("ALL_VIDEOS_") or vid.startswith("Threshold"):
                continue
            raw = (row.get(score_column) or "").strip()
            if raw in ("", "ERROR", "nan", "NaN", "None"):
                continue
            try:
                out[vid] = float(raw)
            except ValueError:
                continue
    return out


# ============================================================
# Adapter dataclass
# ============================================================

CredentialMode = Literal["none", "llm_cli"]
AdapterStatus = Literal["OK", "NOT_IMPLEMENTED"]
# Input parameter names: most use --txt_dir, subject uses --video_dir
InputFlag = Literal["--txt_dir", "--video_dir"]
# Preprocessing types (logic implemented by script_execution):
#   shot      → run get_shot.py to generate <model>.txt scene list in {shot_dir}
#   text_av   → generate text_audio.json / text_video.json / Json/<model>.json
PreprocessKind = Literal["shot", "text_audio", "text_video", "text_av_json", "text_video_style"]


@dataclass
class Adapter:
    status: AdapterStatus = "OK"

    # Directory containing this dimension's script in HAVE (relative to HAVE_ROOT), used as subprocess cwd
    cwd: str = ""

    # This dimension's calc_*.py filename
    script: str = ""

    # Parameter name for input list directory (--txt_dir / --video_dir)
    input_flag: InputFlag = "--txt_dir"

    # Output CSV score column name / sample identifier column name
    score_column: str = "score"
    id_column: str = "video"

    # Extra fixed parameters (may contain placeholders, filled by script_execution)
    extra_args: list[str] = field(default_factory=list)

    # Credentials: llm_cli means append --llm_* flags (injected from .env, omit if empty to use script defaults)
    credential_mode: CredentialMode = "none"

    # Preprocessing dependencies (executed in order)
    preprocess: list[PreprocessKind] = field(default_factory=list)

    # Whether additional inputs are needed (prepared by script_execution in staging/)
    needs_shot_dir: bool = False        # multi_shot / av_plausibility / text_av
    needs_text_audio: bool = False      # text_audio / text_av
    needs_text_video: bool = False      # text_video / text_av
    needs_text_av_json: bool = False    # text_av (Json/<model>.json)
    needs_text_video_style: bool = False  # text_video_style (text_video_style.json)


# ============================================================
# 25 Adapters
# Directory names follow current HAVE structure (with spaces, initial caps).
# ============================================================

ADAPTERS: dict[str, Adapter] = {

    # ========== Audio Quality (5) ==========

    "naturalness": Adapter(
        cwd="Audio Quality/Naturalness",
        script="calc_naturalness.py",
        score_column="norm_score_0_1",
    ),

    "purity": Adapter(
        cwd="Audio Quality/Purity",
        script="calc_purity.py",
        score_column="score",
    ),

    "speech_clarity": Adapter(
        cwd="Audio Quality/Speech Clarity",
        script="calc_speech_clarity.py",
        score_column="c_score",
    ),

    "stability": Adapter(
        cwd="Audio Quality/Stability",
        script="calc_stability.py",
        score_column="final_score",
    ),

    "frequency_fullness": Adapter(
        cwd="Audio Quality/Acoustic Fullness",
        script="calc_acoustic_fullness.py",
        score_column="score",
        credential_mode="llm_cli",
    ),

    # ========== Video-Audio Coherence (11) ==========

    "subject_consistency": Adapter(
        cwd="Audio-Video Consistency/Subject Consistency",
        script="calc_subject_consistency.py",
        input_flag="--video_dir",                 # semantically same as txt_dir (directory with list txt files)
        score_column="final_S",
    ),

    "action_consistency": Adapter(
        cwd="Audio-Video Consistency/Action Consistency",
        script="calc_action_consistency.py",
        score_column="score",
        credential_mode="llm_cli",
    ),

    "scene_consistency": Adapter(
        cwd="Audio-Video Consistency/Scene Consistency",
        script="calc_scene_consistency.py",
        score_column="score",
        credential_mode="llm_cli",
    ),

    "causality_consistency": Adapter(
        cwd="Audio-Video Consistency/Causality Consistency",
        script="calc_causality_consistency.py",
        score_column="score",
        credential_mode="llm_cli",
    ),

    "scale_consistency": Adapter(
        cwd="Audio-Video Consistency/Scale Consistency",
        script="calc_scale_consistency.py",
        score_column="score",
        credential_mode="llm_cli",
    ),

    "spatial_consistency": Adapter(
        cwd="Audio-Video Consistency/Spatial Consistency",
        script="calc_spatial_consistency.py",
        score_column="score",
    ),

    "atmosphere_consistency": Adapter(
        cwd="Audio-Video Consistency/Atmosphere Consistency",
        script="calc_atmosphere_consistency.py",
        score_column="score",
        credential_mode="llm_cli",
    ),

    "lip_synchronization": Adapter(
        cwd="Audio-Video Consistency/Lip Synchronization",
        script="calc_lip_synchronization.py",
        score_column="final_score",
        # Script defaults to writing SyncNet intermediate products to intermediate/
        # in its own directory; explicitly point to staging to keep HAVE read-only.
        extra_args=["--intermediate_dir", "{inter_dir}"],
    ),

    "time_synchronization": Adapter(
        cwd="Audio-Video Consistency/Time Synchronization",
        script="calc_time_synchronization.py",
        score_column="score",
    ),

    "multi_shot_consistency": Adapter(
        cwd="Audio-Video Consistency/Multi-Shot Consistency",
        script="calc_multi_shot_consistency.py",
        score_column="final_S",
        extra_args=["--shot_dir", "{shot_dir}"],
        preprocess=["shot"],
        needs_shot_dir=True,
    ),

    "audio_video_plausibility": Adapter(
        cwd="Audio-Video Consistency/Audio-Video Plausibility",
        script="calc_video_audio_plausibility.py",
        score_column="total_score",
        extra_args=["--shot_dir", "{shot_dir}"],
        preprocess=["shot"],
        needs_shot_dir=True,
    ),

    # ========== Condition Consistency (4) ==========
    # Execution order: see HAVE/README.md — text_audio / text_video text must be
    # prepared before text_av. Agent generates these text JSONs itself
    # (does not run HAVE's get_text.py because it hardcodes HAVE directory writes
    # and depends on benchmark id_prompt.csv); LLM extracts from user prompt on-the-fly, injected to staging.

    "text_audio_consistency": Adapter(
        cwd="Condition Consistency/Text-Audio Consistency",
        script="calc_text_audio_consistency.py",
        score_column="score",
        extra_args=["--text_audio_json", "{text_json}"],
        preprocess=["text_audio"],
        needs_text_audio=True,
    ),

    "text_video_consistency": Adapter(
        cwd="Condition Consistency/Text-Video Consistency",
        script="calc_text_video_consistency.py",
        score_column="score",
        extra_args=["--text_video_json", "{text_json}"],
        preprocess=["text_video"],
        needs_text_video=True,
    ),

    "text_av_consistency": Adapter(
        cwd="Condition Consistency/Text-AV Consistency",
        script="calc_text_video_audio_consistency.py",
        score_column="total_score",
        extra_args=["--json_dir", "{json_dir}", "--shot_dir", "{shot_dir}"],
        preprocess=["shot", "text_audio", "text_video", "text_av_json"],
        needs_shot_dir=True,
        needs_text_audio=True,
        needs_text_video=True,
        needs_text_av_json=True,
    ),

    "text_video_style_consistency": Adapter(
        cwd="Condition Consistency/Text-Video Style Consistency",
        script="calc_text_video_style_consistency.py",
        score_column="score",
        extra_args=["--text_video_style_json", "{text_style_json}"],
        preprocess=["text_video_style"],
        needs_text_video_style=True,
    ),

    # ========== Video Quality (5) ==========
    # Interface isomorphic to Audio Quality: --txt_dir input, --out_dir output,
    # score_<model>.txt (header video,score,video_path), no LLM, no preprocessing.

    "image_quality": Adapter(
        cwd="Video Quality/Image Quality",
        script="calc_image_quality.py",
        score_column="score",
    ),

    "aesthetic_quality": Adapter(
        cwd="Video Quality/Aesthetic Quality",
        script="calc_aesthetic_quality.py",
        score_column="score",
    ),

    "background_consistency": Adapter(
        cwd="Video Quality/Background Consistency",
        script="calc_background_consistency.py",
        score_column="score",
    ),

    "human_identity": Adapter(
        cwd="Video Quality/Human Identity Consistency",
        script="calc_human_identity_consistency.py",
        score_column="score",
    ),

    "human_clothes": Adapter(
        cwd="Video Quality/Human Clothes Consistency",
        script="calc_human_clothes_consistency.py",
        score_column="score",
    ),
}


# ============================================================
# Validation: ADAPTERS keys must correspond one-to-one with dimensions.yaml names
# ============================================================

def _validate_against_yaml() -> None:
    import yaml
    yaml_path = Path(__file__).with_name("dimensions.yaml")
    with open(yaml_path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    yaml_names = {d["name"] for d in spec["dimensions"]}
    adapter_names = set(ADAPTERS.keys())
    assert yaml_names == adapter_names, (
        f"yaml/adapters dimensions mismatch:\n"
        f"  yaml has, adapters lacks: {yaml_names - adapter_names}\n"
        f"  adapters has, yaml lacks: {adapter_names - yaml_names}"
    )
    for d in spec["dimensions"]:
        a = ADAPTERS[d["name"]]
        assert d["implemented"] == (a.status == "OK"), (
            f"{d['name']}: yaml.implemented={d['implemented']} vs status={a.status}"
        )
    # Each OK adapter must have cwd and script, and script file must actually exist
    for name, a in ADAPTERS.items():
        if a.status != "OK":
            continue
        assert a.cwd, f"{name}: OK adapter missing cwd"
        assert a.script, f"{name}: OK adapter missing script"
        if not (HAVE_ROOT / a.cwd).is_dir():
            print(f"[warn] {name}: HAVE directory does not exist {HAVE_ROOT / a.cwd}")
        elif not (HAVE_ROOT / a.cwd / a.script).is_file():
            print(f"[warn] {name}: script does not exist {HAVE_ROOT / a.cwd / a.script}")


if __name__ == "__main__":
    _validate_against_yaml()
    ok = sum(1 for a in ADAPTERS.values() if a.status == "OK")
    ph = sum(1 for a in ADAPTERS.values() if a.status == "NOT_IMPLEMENTED")
    print(f"OK: {len(ADAPTERS)} adapters, {ok} implemented, {ph} placeholder")
