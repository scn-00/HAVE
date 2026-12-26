"""
Adapter registry — registers all 25 evaluation dimensions of the HAVE repository
(30 calc_*.py scripts total, including v1/v2 dual versions on 5 dimensions) as
declarative specs (paths / commands / score parsing) for table-driven execution
by tools/script_execution.py.

Design principle: HAVE directory remains strictly read-only during Agent runs.
  - Input: directory containing `<model>.txt` video path lists (--txt_dir for most
    scripts; --video_dir for subject_consistency with identical semantics).
  - Output: --out_dir pointing to Agent's runs/<ts>/raw/<dim>/ directory, producing
    score_<stem>.txt (CSV with header + trailing ALL_VIDEOS_* summary lines).
  - Score column: varies per dimension/variant (configured on VariantSpec).
  - v1/v2 variants: dual-version dimensions register {"v1": ..., "v2": ...} with
    default_variant="v1". Single-version dimensions
    register {"default": ...}.
  - Invalid sentinels: Human Identity Consistency and Human Clothes Consistency
    write score=-1.0 for invalid/inapplicable videos; filter_neg_one=True excludes
    those sentinel values during both raw parsing and Min-Max normalization, while
    legitimate negative cosine similarity scores in other dimensions are preserved.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# Repo root: .../code -> HAVE code root is code/HAVE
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
    filter_neg_one: bool = False,
) -> dict[str, float]:
    """
    Parse score_<model>.txt produced by a HAVE evaluator script.

    Format: first row header, subsequent rows per-video records, trailing blank
    or ALL_VIDEOS_* / SKIPPED / Threshold summary lines. Returns {video_id: score}
    over meaningful finite numeric entries.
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
            if (
                not vid
                or vid.startswith("ALL_VIDEOS")
                or vid.startswith("SKIPPED")
                or vid.startswith("Threshold")
            ):
                continue
            raw = (row.get(score_column) or "").strip()
            if not raw or "ERROR" in raw.upper() or raw.upper() in ("N/A", "NONE", "NAN"):
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            if not math.isfinite(val):
                continue
            if filter_neg_one and (val < 0.0 or abs(val - (-1.0)) < 1e-9):
                continue
            out[vid] = val
    return out


# ============================================================
# Adapter / VariantSpec dataclass
# ============================================================

CredentialMode = Literal["none", "llm_cli"]
AdapterStatus = Literal["OK", "NOT_IMPLEMENTED"]
InputFlag = Literal["--txt_dir", "--video_dir"]
PreprocessKind = Literal["shot", "text_audio", "text_video", "text_av_json", "text_video_style"]


@dataclass
class VariantSpec:
    """Execution specification for a single script version."""
    script: str
    score_column: str
    extra_args: list[str] = field(default_factory=list)
    id_column: str = "video"


@dataclass
class Adapter:
    status: AdapterStatus = "OK"

    # Relative directory under HAVE_ROOT (used as subprocess cwd)
    cwd: str = ""

    # CLI input list directory flag (--txt_dir or --video_dir)
    input_flag: InputFlag = "--txt_dir"

    # Version registry: {"default": ...} for single-version dims, {"v1": ..., "v2": ...} for dual-version dims
    variants: dict[str, VariantSpec] = field(default_factory=dict)
    default_variant: str = "default"

    # Shared extra CLI args appended across all variants of this adapter
    extra_args: list[str] = field(default_factory=list)

    # Whether score == -1.0 (< 0) denotes an invalid/skipped video sentinel (VBench-2.0 human dims)
    filter_neg_one: bool = False

    # Credentials: llm_cli appends --llm_* flags from environment variables if set
    credential_mode: CredentialMode = "none"

    # Preprocessing steps (executed in order)
    preprocess: list[PreprocessKind] = field(default_factory=list)

    # Extra staging input flags
    needs_shot_dir: bool = False
    needs_text_audio: bool = False
    needs_text_video: bool = False
    needs_text_av_json: bool = False
    needs_text_video_style: bool = False

    def variant(self, name: str | None = None) -> VariantSpec:
        key = name or self.default_variant
        if key not in self.variants:
            raise KeyError(
                f"variant {key!r} not in {sorted(self.variants)} for adapter {self.cwd!r}"
            )
        return self.variants[key]

    @property
    def script(self) -> str:
        return self.variant().script

    @property
    def score_column(self) -> str:
        return self.variant().score_column

    @property
    def id_column(self) -> str:
        return self.variant().id_column


# ============================================================
# 25 Dimension Adapters
# ============================================================

ADAPTERS: dict[str, Adapter] = {

    # ========== Audio Quality (5) ==========

    "naturalness": Adapter(
        cwd="Audio Quality/Naturalness",
        variants={
            "v1": VariantSpec("calc_naturalness_v1.py", score_column="norm_score_0_1"),
            "v2": VariantSpec("calc_naturalness_v2.py", score_column="utmos_score"),
        },
        default_variant="v1",
    ),

    "purity": Adapter(
        cwd="Audio Quality/Purity",
        variants={"default": VariantSpec("calc_purity.py", score_column="score")},
    ),

    "speech_clarity": Adapter(
        cwd="Audio Quality/Speech Clarity",
        variants={
            "v1": VariantSpec("calc_speech_clarity_v1.py", score_column="c_score"),
            "v2": VariantSpec("calc_speech_clarity_v2.py", score_column="c_score"),
        },
        default_variant="v1",
    ),

    "stability": Adapter(
        cwd="Audio Quality/Stability",
        variants={
            "v1": VariantSpec("calc_stability_v1.py", score_column="final_score"),
            "v2": VariantSpec("calc_stability_v2.py", score_column="final_score"),
        },
        default_variant="v1",
    ),

    "frequency_fullness": Adapter(
        cwd="Audio Quality/Acoustic Fullness",
        variants={"default": VariantSpec("calc_acoustic_fullness.py", score_column="score")},
        credential_mode="llm_cli",
    ),

    # ========== Audio-Video Consistency (11) ==========

    "subject_consistency": Adapter(
        cwd="Audio-Video Consistency/Subject Consistency",
        input_flag="--video_dir",
        variants={"default": VariantSpec("calc_subject_consistency.py", score_column="final_S")},
    ),

    "action_consistency": Adapter(
        cwd="Audio-Video Consistency/Action Consistency",
        variants={
            "v1": VariantSpec("calc_action_consistency_v1.py", score_column="score"),
            "v2": VariantSpec("calc_action_consistency_v2.py", score_column="score"),
        },
        default_variant="v1",
        credential_mode="llm_cli",
    ),

    "scene_consistency": Adapter(
        cwd="Audio-Video Consistency/Scene Consistency",
        variants={"default": VariantSpec("calc_scene_consistency.py", score_column="score")},
        credential_mode="llm_cli",
    ),

    "causality_consistency": Adapter(
        cwd="Audio-Video Consistency/Causality Consistency",
        variants={
            "v1": VariantSpec("calc_causality_consistency_v1.py", score_column="score"),
            "v2": VariantSpec("calc_causality_consistency_v2.py", score_column="score"),
        },
        default_variant="v1",
        credential_mode="llm_cli",
    ),

    "scale_consistency": Adapter(
        cwd="Audio-Video Consistency/Scale Consistency",
        variants={"default": VariantSpec("calc_scale_consistency.py", score_column="score")},
        credential_mode="llm_cli",
    ),

    "spatial_consistency": Adapter(
        cwd="Audio-Video Consistency/Spatial Consistency",
        variants={"default": VariantSpec("calc_spatial_consistency.py", score_column="score")},
    ),

    "atmosphere_consistency": Adapter(
        cwd="Audio-Video Consistency/Atmosphere Consistency",
        variants={"default": VariantSpec("calc_atmosphere_consistency.py", score_column="score")},
        credential_mode="llm_cli",
    ),

    "lip_synchronization": Adapter(
        cwd="Audio-Video Consistency/Lip Synchronization",
        variants={"default": VariantSpec("calc_lip_synchronization.py", score_column="final_score")},
        extra_args=["--intermediate_dir", "{inter_dir}"],
    ),

    "time_synchronization": Adapter(
        cwd="Audio-Video Consistency/Time Synchronization",
        variants={"default": VariantSpec("calc_time_synchronization.py", score_column="score")},
    ),

    "multi_shot_consistency": Adapter(
        cwd="Audio-Video Consistency/Multi-Shot Consistency",
        variants={"default": VariantSpec("calc_multi_shot_consistency.py", score_column="final_S")},
        extra_args=["--shot_dir", "{shot_dir}"],
        preprocess=["shot"],
        needs_shot_dir=True,
    ),

    "audio_video_plausibility": Adapter(
        cwd="Audio-Video Consistency/Audio-Video Plausibility",
        variants={"default": VariantSpec("calc_video_audio_plausibility.py", score_column="total_score")},
        extra_args=["--shot_dir", "{shot_dir}"],
        preprocess=["shot"],
        needs_shot_dir=True,
    ),

    # ========== Condition Consistency (4) ==========

    "text_audio_consistency": Adapter(
        cwd="Condition Consistency/Text-Audio Consistency",
        variants={"default": VariantSpec("calc_text_audio_consistency.py", score_column="score")},
        extra_args=["--text_audio_json", "{text_json}"],
        preprocess=["text_audio"],
        needs_text_audio=True,
    ),

    "text_video_consistency": Adapter(
        cwd="Condition Consistency/Text-Video Consistency",
        variants={"default": VariantSpec("calc_text_video_consistency.py", score_column="score")},
        extra_args=["--text_video_json", "{text_json}"],
        preprocess=["text_video"],
        needs_text_video=True,
    ),

    "text_av_consistency": Adapter(
        cwd="Condition Consistency/Text-AV Consistency",
        variants={"default": VariantSpec("calc_text_video_audio_consistency.py", score_column="total_score")},
        extra_args=["--json_dir", "{json_dir}", "--shot_dir", "{shot_dir}"],
        preprocess=["shot", "text_audio", "text_video", "text_av_json"],
        needs_shot_dir=True,
        needs_text_audio=True,
        needs_text_video=True,
        needs_text_av_json=True,
    ),

    "text_video_style_consistency": Adapter(
        cwd="Condition Consistency/Text-Video Style Consistency",
        variants={"default": VariantSpec("calc_text_video_style_consistency.py", score_column="score")},
        extra_args=["--text_video_style_json", "{text_style_json}"],
        preprocess=["text_video_style"],
        needs_text_video_style=True,
    ),

    # ========== Video Quality (5) ==========

    "image_quality": Adapter(
        cwd="Video Quality/Image Quality",
        variants={"default": VariantSpec("calc_image_quality.py", score_column="score")},
    ),

    "aesthetic_quality": Adapter(
        cwd="Video Quality/Aesthetic Quality",
        variants={"default": VariantSpec("calc_aesthetic_quality.py", score_column="score")},
    ),

    "background_consistency": Adapter(
        cwd="Video Quality/Background Consistency",
        variants={"default": VariantSpec("calc_background_consistency.py", score_column="score")},
    ),

    "human_identity": Adapter(
        cwd="Video Quality/Human Identity Consistency",
        variants={"default": VariantSpec("calc_human_identity_consistency.py", score_column="score")},
        filter_neg_one=True,
    ),

    "human_clothes": Adapter(
        cwd="Video Quality/Human Clothes Consistency",
        variants={"default": VariantSpec("calc_human_clothes_consistency.py", score_column="score")},
        filter_neg_one=True,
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
    for name, a in ADAPTERS.items():
        if a.status != "OK":
            continue
        assert a.cwd, f"{name}: OK adapter missing cwd"
        assert a.variants, f"{name}: OK adapter missing variants"
        assert a.default_variant in a.variants, (
            f"{name}: default_variant={a.default_variant!r} not in {sorted(a.variants)}"
        )
        if not (HAVE_ROOT / a.cwd).is_dir():
            raise AssertionError(f"{name}: HAVE directory does not exist {HAVE_ROOT / a.cwd}")
        for vname, vspec in a.variants.items():
            sp = HAVE_ROOT / a.cwd / vspec.script
            if not sp.is_file():
                raise AssertionError(f"{name}[{vname}]: script does not exist {sp}")


if __name__ == "__main__":
    _validate_against_yaml()
    ok = sum(1 for a in ADAPTERS.values() if a.status == "OK")
    dual = sum(1 for a in ADAPTERS.values() if len(a.variants) > 1)
    total_scripts = sum(len(a.variants) for a in ADAPTERS.values() if a.status == "OK")
    print(f"OK: {len(ADAPTERS)} adapters ({ok} implemented, {dual} dual-version, {total_scripts} scripts total)")
