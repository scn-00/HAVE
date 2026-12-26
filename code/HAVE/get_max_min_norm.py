#!/usr/bin/env python3
"""
get_max_min_norm.py

Min-Max score normalization across all 25 dimensions (4 domains) of the HAVE evaluation framework.

Key behaviors:
  1. Traverses all 4 domains: Audio Quality, Audio-Video Consistency,
     Condition Consistency, and Video Quality.
  2. Locates each dimension's Score directories (Score / Score_v1 / Score_v2).
  3. Extracts only meaningful numerical scores from each score_*.txt:
     - Targets the dimension's primary score column.
     - Filters out empty strings, ERROR, N/A, NaN, +/-inf, and summary lines
       (ALL_VIDEOS_*, SKIPPED*, Threshold*).
     - Filters out invalid-video sentinel -1 (-1.0) in Human Identity Consistency
       and Human Clothes Consistency, while preserving legitimate negative cosine
       similarity scores (e.g., Audio-Video Plausibility, Subject Consistency).
  4. Computes global min/max across all valid samples of that dimension/version
     and normalizes via (val - min) / (max - min).
  5. Supports two modes when a dimension has only 1 valid sample or all valid
     samples share the exact same score (max == min):
     - "keep" (DEFAULT): Do not alter equal/single scores; keep original score.
     - "normalize": Map equal/single scores to a constant value (default: 0.5).
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

HAVE_ROOT = Path(__file__).resolve().parent

TOP_DOMAINS = [
    "Audio Quality",
    "Audio-Video Consistency",
    "Condition Consistency",
    "Video Quality",
]

SCORE_COLUMN_NAMES = [
    "score",
    "final_score",
    "c_score",
    "utmos_score",
    "norm_score_0_1",
    "total_score",
    "final_s",
]

# Dimensions where score == -1.0 is an invalid/skipped video sentinel (VBench-2.0 convention),
# NOT a real evaluation score.
NEGATIVE_ONE_SENTINEL_DIMS = {
    "human_identity",
    "human_clothes",
    "human identity consistency",
    "human clothes consistency",
}

EqualMode = Literal["keep", "normalize"]


def uses_neg_one_sentinel(dim_name: Optional[str]) -> bool:
    if not dim_name:
        return False
    return dim_name.strip().lower() in NEGATIVE_ONE_SENTINEL_DIMS


def is_meaningful_score(val: float, dim_name: Optional[str] = None) -> bool:
    """Return True if val is a finite, meaningful evaluation score for dim_name."""
    if not math.isfinite(val):
        return False
    if uses_neg_one_sentinel(dim_name) and (val < 0.0 or abs(val - (-1.0)) < 1e-9):
        return False
    return True


def find_score_dirs(dim_dir: Path) -> List[Path]:
    out: List[Path] = []
    for item in sorted(dim_dir.iterdir()):
        if item.is_dir() and re.match(r"^Score(_v\d+)?$", item.name):
            out.append(item)
    return out


def detect_score_col(
    header_parts: List[str], preferred_column: Optional[str] = None
) -> Optional[int]:
    lower = [h.strip().lower() for h in header_parts]
    if preferred_column and preferred_column.strip().lower() in lower:
        return lower.index(preferred_column.strip().lower())
    for name in SCORE_COLUMN_NAMES:
        if name in lower:
            return lower.index(name)
    return None


def detect_vp_col(header_parts: List[str]) -> int:
    lower = [h.strip().lower() for h in header_parts]
    if "video_path" in lower:
        return lower.index("video_path")
    return len(header_parts) - 1


def parse_score_file(
    filepath: Path,
    *,
    score_column: Optional[str] = None,
    dim_name: Optional[str] = None,
) -> Tuple[Optional[Path], List[Tuple[str, Optional[float], str]], Optional[Tuple[int, int]]]:
    """
    Parse a HAVE score_*.txt CSV file.
    Returns (filepath, [(video_stem, valid_score_or_None, video_path), ...], (score_col, vp_col)).
    """
    if not filepath.exists():
        return None, [], None
    lines = filepath.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        return None, [], None

    inferred_dim = dim_name or filepath.parent.parent.name
    header_parts = next(csv.reader([lines[0]]))
    header_parts = [h.strip() for h in header_parts]
    score_col = detect_score_col(header_parts, preferred_column=score_column)
    vp_col = detect_vp_col(header_parts)

    if score_col is None:
        print(f"    [WARN] score column not found: {filepath.name} -> {lines[0]}")
        return None, [], None

    records: List[Tuple[str, Optional[float], str]] = []
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith("ALL_VIDEOS")
            or stripped.startswith("SKIPPED")
            or stripped.startswith("Threshold")
        ):
            continue

        parts = next(csv.reader(io.StringIO(stripped)))
        if len(parts) <= max(score_col, vp_col):
            continue

        video = parts[0].strip()
        raw = parts[score_col].strip()
        video_path = parts[vp_col].strip()

        if not video:
            continue

        if not raw or "ERROR" in raw.upper() or raw.upper() in ("N/A", "NONE", "NAN"):
            records.append((video, None, video_path))
            continue

        try:
            val = float(raw)
        except ValueError:
            records.append((video, None, video_path))
            continue

        if not is_meaningful_score(val, inferred_dim):
            records.append((video, None, video_path))
            continue

        records.append((video, val, video_path))

    return filepath, records, (score_col, vp_col)


def minmax_normalize_values(
    values: List[float],
    *,
    equal_mode: EqualMode = "keep",
    equal_value: float = 0.5,
) -> Tuple[List[float], Dict[str, object]]:
    """
    Min-Max normalize a list of meaningful finite numeric scores for one dimension.

    equal_mode:
      - "keep" (default): When n == 1 or max == min, keep original scores unchanged.
      - "normalize": When n == 1 or max == min, set normalized scores to equal_value (0.5).
    """
    if equal_mode not in ("keep", "normalize"):
        raise ValueError(f"equal_mode must be 'keep' or 'normalize', got {equal_mode!r}")

    if not values:
        return [], {
            "n_valid": 0,
            "min": None,
            "max": None,
            "range": None,
            "equal_mode": equal_mode,
            "action": "empty",
        }

    s_min = float(min(values))
    s_max = float(max(values))
    s_range = s_max - s_min

    if s_range < 1e-12:
        if equal_mode == "keep":
            norm_list = [float(v) for v in values]
            action = "kept_original"
        else:
            norm_list = [float(equal_value) for _ in values]
            action = "constant"
    else:
        norm_list = [float((v - s_min) / s_range) for v in values]
        action = "minmax"

    return norm_list, {
        "n_valid": len(values),
        "min": s_min,
        "max": s_max,
        "range": s_range,
        "equal_mode": equal_mode,
        "action": action,
    }


def process_score_dir(
    score_dir: Path,
    *,
    norm_dir: Optional[Path] = None,
    score_column: Optional[str] = None,
    dim_name: Optional[str] = None,
    equal_mode: EqualMode = "keep",
    equal_value: float = 0.5,
    verbose: bool = True,
) -> Optional[Dict[str, object]]:
    """
    Normalize all score_*.txt files in score_dir using global min/max across all
    valid samples in score_dir, and write normalized files to norm_dir.
    """
    if norm_dir is None:
        norm_dir = score_dir.parent / f"{score_dir.name}_norm"

    score_files = sorted(score_dir.glob("score_*.txt"))
    if not score_files:
        return None

    inferred_dim = dim_name or score_dir.parent.name
    file_data: List[Tuple[Path, List[Tuple[str, Optional[float], str]]]] = []
    all_vals: List[float] = []

    for sf in score_files:
        fp, records, _ = parse_score_file(
            sf, score_column=score_column, dim_name=inferred_dim
        )
        if fp is None:
            continue
        file_data.append((fp, records))
        for _, val, _ in records:
            if val is not None:
                all_vals.append(val)

    if not all_vals:
        if verbose:
            print(f"    [WARN] no valid meaningful scores in {score_dir}")
        return {
            "score_dir": str(score_dir),
            "norm_dir": str(norm_dir),
            "stats": {
                "n_valid": 0,
                "min": None,
                "max": None,
                "range": None,
                "equal_mode": equal_mode,
                "action": "empty",
            },
            "files": {},
        }

    norm_all, stats = minmax_normalize_values(
        all_vals, equal_mode=equal_mode, equal_value=equal_value
    )
    if verbose:
        print(
            f"    {score_dir.name}: min={stats['min']:.6f}  max={stats['max']:.6f}  "
            f"range={stats['range']:.6f}  n_scores={stats['n_valid']}  "
            f"action={stats['action']}"
        )

    norm_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    per_file_scores: Dict[str, Dict[str, float]] = {}

    for fp, records in file_data:
        out_lines = ["video,score,video_path"]
        norm_vals: List[float] = []
        stem_scores: Dict[str, float] = {}

        for video, val, vp in records:
            if val is None:
                out_lines.append(f"{video},,{vp}")
            else:
                nv = norm_all[idx]
                idx += 1
                norm_vals.append(nv)
                stem_scores[video] = nv
                out_lines.append(f"{video},{nv:.6f},{vp}")

        out_lines.append("")
        if norm_vals:
            avg = float(sum(norm_vals) / len(norm_vals))
            out_lines.append(f"ALL_VIDEOS_AVG_SCORE = {avg:.6f} (n={len(norm_vals)})")
        else:
            out_lines.append("ALL_VIDEOS_AVG_SCORE = none")

        out_path = norm_dir / fp.name
        out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        per_file_scores[fp.name] = stem_scores

    if verbose:
        print(f"    -> {norm_dir}")

    return {
        "score_dir": str(score_dir),
        "norm_dir": str(norm_dir),
        "stats": stats,
        "files": per_file_scores,
    }


def run_all_have_dirs(
    have_root: Path = HAVE_ROOT,
    *,
    equal_mode: EqualMode = "keep",
    equal_value: float = 0.5,
    norm_suffix: str = "_norm",
) -> None:
    print(f"[get_max_min_norm] have_root={have_root} | equal_mode={equal_mode}")
    for domain in TOP_DOMAINS:
        top_dir = have_root / domain
        if not top_dir.exists():
            print(f"[SKIP] {top_dir}")
            continue

        print(f"\n{'=' * 60}")
        print(top_dir.name)
        print(f"{'=' * 60}")

        for dim_dir in sorted(top_dir.iterdir()):
            if not dim_dir.is_dir() or dim_dir.name == "VBench":
                continue
            score_dirs = find_score_dirs(dim_dir)
            if not score_dirs:
                continue
            print(f"\n  [{dim_dir.name}]")
            for sd in score_dirs:
                target_norm = sd.parent / f"{sd.name}{norm_suffix}"
                process_score_dir(
                    sd,
                    norm_dir=target_norm,
                    dim_name=dim_dir.name,
                    equal_mode=equal_mode,
                    equal_value=equal_value,
                    verbose=True,
                )


def main(default_equal_mode: EqualMode = "keep") -> None:
    ap = argparse.ArgumentParser(
        description="Min-Max score normalization across all 25 HAVE dimensions."
    )
    ap.add_argument(
        "--have-root",
        type=str,
        default=str(HAVE_ROOT),
        help="Path to HAVE root directory (default: directory of this script)",
    )
    ap.add_argument(
        "--equal-mode",
        choices=["keep", "normalize"],
        default=default_equal_mode,
        help=(
            "Behavior when all valid samples in a dimension have the same score "
            "(or single sample): 'keep' preserves original scores (default); "
            "'normalize' maps them to --equal-value."
        ),
    )
    ap.add_argument(
        "--equal-value",
        type=float,
        default=0.5,
        help="Target value used when --equal-mode=normalize and max == min (default: 0.5)",
    )
    ap.add_argument(
        "--norm-suffix",
        type=str,
        default="_norm",
        help="Output folder suffix appended to Score dir name (default: _norm)",
    )
    args = ap.parse_args()

    run_all_have_dirs(
        Path(args.have_root).resolve(),
        equal_mode=args.equal_mode,
        equal_value=args.equal_value,
        norm_suffix=args.norm_suffix,
    )


if __name__ == "__main__":
    main()
