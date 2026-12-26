"""
Results collection — aggregate per-dimension execution and normalization results
into long-table scores.csv (retaining both raw_score and normalized score) and
prepare a structured summary for baseline_compare and report_gen.
"""
from __future__ import annotations

import csv
from statistics import mean

from Agent.core.state import RunContext


def results_collection(exec_results: list[dict], run_ctx: RunContext) -> dict:
    """
    exec_results: list of return dicts from script_execution -> score_normalization.

    Write scores.csv (long table with raw_score and normalized score), return aggregated:
      {
        "rows": [{sample_id, dim, variant, raw_score, score, status}],
        "per_dim": {dim: {"n":int, "mean":float, "raw_mean":float, "variant":str, "norm_action":str, "status":str}},
        "per_sample": {sample_id: {dim: score}},
        "per_sample_raw": {sample_id: {dim: raw_score}},
        "failures": [{dim, status, error}],
      }
    """
    rows: list[dict] = []
    per_sample: dict[str, dict[str, float]] = {}
    per_sample_raw: dict[str, dict[str, float]] = {}
    per_dim: dict[str, dict] = {}
    failures: list[dict] = []

    for r in exec_results:
        dim = r["dim"]
        variant = r.get("variant") or "default"
        status = r["status"]
        scores = r.get("scores") or {}
        raw_scores = r.get("raw_scores") if r.get("raw_scores") is not None else scores
        norm_action = (r.get("norm_stats") or {}).get("action")

        if status != "ok":
            failures.append({"dim": dim, "status": status, "error": r.get("error")})

        for sid, sc in scores.items():
            raw_sc = raw_scores.get(sid, sc)
            rows.append({
                "sample_id": sid,
                "dim": dim,
                "variant": variant,
                "raw_score": raw_sc,
                "score": sc,
                "status": status,
            })
            per_sample.setdefault(sid, {})[dim] = sc
            if raw_sc is not None:
                per_sample_raw.setdefault(sid, {})[dim] = raw_sc

        if scores:
            valid_raws = [raw_scores[sid] for sid in scores if sid in raw_scores and raw_scores[sid] is not None]
            per_dim[dim] = {
                "n": len(scores),
                "mean": round(mean(scores.values()), 4),
                "raw_mean": round(mean(valid_raws), 4) if valid_raws else None,
                "variant": variant,
                "norm_action": norm_action,
                "status": status,
            }
        else:
            per_dim[dim] = {
                "n": 0,
                "mean": None,
                "raw_mean": None,
                "variant": variant,
                "norm_action": norm_action,
                "status": status,
            }

    # Write long table retaining both raw_score and normalized score
    rows_sorted = sorted(rows, key=lambda x: (x["sample_id"], x["dim"]))
    with open(run_ctx.scores_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["sample_id", "dim", "variant", "raw_score", "score", "status"],
        )
        w.writeheader()
        w.writerows(rows_sorted)

    return {
        "rows": rows_sorted,
        "per_dim": per_dim,
        "per_sample": per_sample,
        "per_sample_raw": per_sample_raw,
        "failures": failures,
    }


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    from Agent.tools.score_normalization import score_normalization

    rc = RunContext(run_dir=Path(tempfile.mkdtemp()))
    fake = [
        {"dim": "purity", "variant": "default", "status": "ok",
         "scores": {"1.Sora_2": 0.8, "2.Sora_2": 0.6}},
        {"dim": "naturalness", "variant": "v1", "status": "ok",
         "scores": {"1.Sora_2": 0.75}},
        {"dim": "lip_synchronization", "variant": "default", "status": "error",
         "scores": {}, "error": "boom"},
    ]
    score_normalization(fake, rc, equal_mode="keep")
    agg = results_collection(fake, rc)
    print("scores.csv →", rc.scores_csv)
    print("per_dim:", agg["per_dim"])
    print("failures:", agg["failures"])
