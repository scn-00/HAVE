"""
Orchestrator — orchestrates five tools through the complete product pipeline.

Input: list[Sample].
Two-stage scheduling:
  Phase A (per-sample, concurrent LLM): video_recognition → dimension_selection
  Invert: convert "sample → selected dimensions" into "dimension → sample list" plan
  Phase B (per-dim, GPU serial): script_execution runs HAVE script per dimension
  Phase C (aggregation + reporting): results_collection → report_gen

Outputs go to runs/<ts>/ (see core/state.py). Single dimension failure does not halt the batch.
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path

from Agent.core.llm_client import CONFIG
from Agent.core.state import RunContext
from Agent.dataset.inputs import Sample, sample_to_dict
from Agent.registry.adapters import ADAPTERS
from Agent.tools.dimension_selection import ALL_DIM_NAMES, dimension_selection
from Agent.tools.baseline_compare import baseline_compare
from Agent.tools.report_gen import report_gen
from Agent.tools.results_collection import results_collection
from Agent.tools.script_execution import script_execution
from Agent.tools.video_recognition import video_recognition


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def _phase_a_one(sem, sample: Sample) -> dict:
    """Single sample: recognition → selection."""
    async with sem:
        rec = await video_recognition(
            video_path=sample.video_path,
            text_prompt=sample.prompt,
            image_ref=sample.image_ref,
        )
        if not rec.get("parse_ok"):
            return {"sample": sample, "rec": rec, "sel": None,
                    "error": "recognition_failed"}
        sel = await dimension_selection(sample, rec)
    return {"sample": sample, "rec": rec, "sel": sel}


def _invert_to_plan(phase_a: list[dict]) -> dict[str, list[dict]]:
    """Convert per-sample selection into {dim: [item]}, item used by script_execution.

    Only retain implemented dimensions (status==OK); placeholder dimensions are skipped even if selected.
    """
    plan: dict[str, list[dict]] = defaultdict(list)
    for r in phase_a:
        sel = r.get("sel")
        if not sel or not sel.get("parse_ok"):
            continue
        s: Sample = r["sample"]
        item = {
            "sample_id": s.id,
            "video_path": s.video_path,
            "prompt": s.prompt,
            "image_ref": s.image_ref,
        }
        for entry in sel.get("selected_dims", []):
            dim = entry.get("dim")
            if dim in ALL_DIM_NAMES and ADAPTERS[dim].status == "OK":
                plan[dim].append(item)
    return dict(plan)


async def evaluate_batch(
    samples: list[Sample],
    only_dims: list[str] | None = None,
    baseline_scores: str | Path | None = None,
) -> RunContext:
    """
    Run the complete pipeline.

    only_dims: if provided, Phase B runs only these dimensions (for debugging).
    baseline_scores: optional model_mean_score.csv for generating baseline comparison reports.
    """
    run_ctx = RunContext.create()

    # Input snapshot
    _write_jsonl(run_ctx.run_dir / "inputs.jsonl",
                 [sample_to_dict(s) for s in samples])

    # ---- Phase A: concurrent recognition + selection ----
    sem = asyncio.Semaphore(CONFIG.get("llm_concurrency", 8))
    phase_a = await asyncio.gather(*[_phase_a_one(sem, s) for s in samples])

    _write_jsonl(run_ctx.run_dir / "recognition.jsonl",
                 [{"sample_id": r["sample"].id, **r["rec"]} for r in phase_a])
    _write_jsonl(run_ctx.run_dir / "selection.jsonl",
                 [{"sample_id": r["sample"].id, **(r["sel"] or {"error": r.get("error")})}
                  for r in phase_a])

    # ---- Invert to plan ----
    plan = _invert_to_plan(phase_a)
    if only_dims:
        plan = {d: v for d, v in plan.items() if d in only_dims}
    run_ctx.plan_json.write_text(
        json.dumps({d: [i["sample_id"] for i in items] for d, items in plan.items()},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")

    print(f"[orchestrator] phase A done. plan: "
          f"{ {d: len(v) for d, v in plan.items()} }")

    # ---- Phase B: GPU serial execution ----
    exec_results: list[dict] = []
    serial = CONFIG.get("gpu_serial", True)
    if serial:
        for dim, items in plan.items():
            print(f"[orchestrator] exec {dim} ({len(items)} samples)...")
            res = await script_execution(dim, items, run_ctx)
            print(f"  → {res['status']} ({res['duration_sec']}s, "
                  f"{len(res['scores'])} scores)")
            exec_results.append(res)
    else:
        exec_results = await asyncio.gather(*[
            script_execution(dim, items, run_ctx)
            for dim, items in plan.items()
        ])

    # ---- Phase C: aggregation + reporting ----
    aggregated = results_collection(exec_results, run_ctx)
    selection_meta = {
        "n_samples": len(samples),
        "dims_planned": {d: len(v) for d, v in plan.items()},
    }
    comparison_summary = None
    if baseline_scores:
        comparison_summary = baseline_compare(aggregated, run_ctx, baseline_scores)
        print(f"[orchestrator] baseline comparison → "
              f"{comparison_summary['comparison_csv']}")

    await report_gen(
        aggregated,
        run_ctx,
        selection_meta=selection_meta,
        comparison_summary=comparison_summary,
    )

    print(f"\n[orchestrator] done → {run_ctx.run_dir}/")
    outputs = "scores.csv / report.md / plan.json"
    if comparison_summary:
        outputs += " / comparison.csv"
    print(f"  {outputs}")
    return run_ctx


# ============================================================
# CLI
# ============================================================

def main() -> None:
    import argparse
    from Agent.dataset.inputs import load_samples, load_samples_jsonl

    ap = argparse.ArgumentParser(description="HAVE evaluation Agent pipeline")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--jsonl", help="JSONL input, each line {prompt, video, image?}")
    g.add_argument("--video", help="Single: video path")
    ap.add_argument("--prompt", help="Single: generation prompt")
    ap.add_argument("--image", default=None, help="Single: reference image for image-to-video (optional)")
    ap.add_argument("--only-dims", nargs="+", default=None,
                    help="(debug) Phase B runs only these dimensions")
    ap.add_argument("--baseline-scores", default=None,
                    help="Optional model_mean_score.csv for generating baseline comparison report")
    args = ap.parse_args()

    if args.jsonl:
        samples = load_samples_jsonl(args.jsonl)
    else:
        if not args.prompt:
            ap.error("--video requires --prompt")
        samples = load_samples([{"prompt": args.prompt, "video": args.video,
                                 "image": args.image}])

    asyncio.run(evaluate_batch(
        samples,
        only_dims=args.only_dims,
        baseline_scores=args.baseline_scores,
    ))


if __name__ == "__main__":
    main()
