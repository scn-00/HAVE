"""
Results collection — aggregate per-dimension execution results into long-table
scores.csv and prepare a structured summary for report_gen
(per-dim mean + per-sample detailed scores + failure list).
"""
from __future__ import annotations

import csv
from statistics import mean

from Agent.core.state import RunContext


def results_collection(exec_results: list[dict], run_ctx: RunContext) -> dict:
    """
    exec_results: list of return dicts from script_execution (one per dimension).

    Write scores.csv (long table), return aggregated:
      {
        "rows": [{sample_id, dim, score, status}],
        "per_dim": {dim: {"n":int, "mean":float, "status":str}},
        "per_sample": {sample_id: {dim: score}},
        "failures": [{dim, status, error}],
      }
    """
    rows: list[dict] = []
    per_sample: dict[str, dict[str, float]] = {}
    per_dim: dict[str, dict] = {}
    failures: list[dict] = []

    for r in exec_results:
        dim = r["dim"]
        status = r["status"]
        scores = r.get("scores") or {}

        if status != "ok":
            failures.append({"dim": dim, "status": status, "error": r.get("error")})

        for sid, sc in scores.items():
            rows.append({
                "sample_id": sid, "dim": dim, "score": sc, "status": status,
            })
            per_sample.setdefault(sid, {})[dim] = sc

        if scores:
            per_dim[dim] = {
                "n": len(scores),
                "mean": round(mean(scores.values()), 4),
                "status": status,
            }
        else:
            per_dim[dim] = {"n": 0, "mean": None, "status": status}

    # Write long table
    rows_sorted = sorted(rows, key=lambda x: (x["sample_id"], x["dim"]))
    with open(run_ctx.scores_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "dim", "score", "status"])
        w.writeheader()
        w.writerows(rows_sorted)

    return {
        "rows": rows_sorted,
        "per_dim": per_dim,
        "per_sample": per_sample,
        "failures": failures,
    }


if __name__ == "__main__":
    # Self-test: construct fake exec_results
    import tempfile
    from pathlib import Path
    rc = RunContext(run_dir=Path(tempfile.mkdtemp()))
    fake = [
        {"dim": "purity", "status": "ok",
         "scores": {"1.Sora_2": 0.8, "2.Sora_2": 0.6}},
        {"dim": "lip_synchronization", "status": "error",
         "scores": {}, "error": "boom"},
    ]
    agg = results_collection(fake, rc)
    print("scores.csv →", rc.scores_csv)
    print("per_dim:", agg["per_dim"])
    print("failures:", agg["failures"])
