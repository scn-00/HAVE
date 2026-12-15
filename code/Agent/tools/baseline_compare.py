"""
Baseline comparison for model-level per-dimension mean scores.

The baseline CSV is expected to contain one row per dimension. Common column
names are accepted:
  - dimension: dim / dimension / metric / name
  - score: score / mean / mean_score / value
"""
from __future__ import annotations

import csv
from pathlib import Path

from Agent.core.state import RunContext

_DIM_COLUMNS = ("dim", "dimension", "metric", "name")
_SCORE_COLUMNS = ("score", "mean", "mean_score", "value")


def _pick_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str:
    normalized = {f.strip().lower(): f for f in fieldnames}
    for c in candidates:
        if c in normalized:
            return normalized[c]
    raise ValueError(
        f"CSV must contain one of columns {candidates}, got {fieldnames}"
    )


def _read_baseline(path: Path) -> dict[str, float]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("baseline CSV has no header")
        dim_col = _pick_column(reader.fieldnames, _DIM_COLUMNS)
        score_col = _pick_column(reader.fieldnames, _SCORE_COLUMNS)

        out: dict[str, float] = {}
        for row in reader:
            dim = (row.get(dim_col) or "").strip()
            score_raw = (row.get(score_col) or "").strip()
            if not dim or not score_raw:
                continue
            try:
                out[dim] = float(score_raw)
            except ValueError as e:
                raise ValueError(
                    f"invalid score for dim {dim!r}: {score_raw!r}"
                ) from e
    return out


def baseline_compare(
    aggregated: dict,
    run_ctx: RunContext,
    baseline_csv: str | Path,
    unchanged_threshold: float = 0.01,
) -> dict:
    """
    Compare current per-dimension means against a model_mean_score.csv baseline.

    Writes:
      - comparison.csv

    Returns a compact summary dict for report generation.
    """
    baseline_path = Path(baseline_csv)
    baseline = _read_baseline(baseline_path)

    current = {
        dim: info.get("mean")
        for dim, info in aggregated.get("per_dim", {}).items()
        if info.get("mean") is not None
    }

    compared_rows: list[dict] = []
    for dim in sorted(set(current) & set(baseline)):
        current_score = float(current[dim])
        baseline_score = float(baseline[dim])
        delta = current_score - baseline_score
        if delta > unchanged_threshold:
            status = "improved"
        elif delta < -unchanged_threshold:
            status = "degraded"
        else:
            status = "unchanged"
        compared_rows.append({
            "dim": dim,
            "current_mean": round(current_score, 4),
            "baseline_mean": round(baseline_score, 4),
            "delta": round(delta, 4),
            "status": status,
        })

    missing_in_baseline = sorted(set(current) - set(baseline))
    missing_in_current = sorted(set(baseline) - set(current))

    comparison_csv = run_ctx.run_dir / "comparison.csv"
    with open(comparison_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["dim", "current_mean", "baseline_mean", "delta", "status"],
        )
        w.writeheader()
        w.writerows(compared_rows)

    deltas = [r["delta"] for r in compared_rows]
    improved = [r for r in compared_rows if r["status"] == "improved"]
    degraded = [r for r in compared_rows if r["status"] == "degraded"]

    return {
        "baseline_csv": str(baseline_path),
        "comparison_csv": str(comparison_csv),
        "n_compared": len(compared_rows),
        "mean_delta": round(sum(deltas) / len(deltas), 4) if deltas else None,
        "improved_dims": [r["dim"] for r in sorted(
            improved, key=lambda x: x["delta"], reverse=True
        )],
        "degraded_dims": [r["dim"] for r in sorted(
            degraded, key=lambda x: x["delta"]
        )],
        "missing_in_baseline": missing_in_baseline,
        "missing_in_current": missing_in_current,
        "rows": compared_rows,
    }
