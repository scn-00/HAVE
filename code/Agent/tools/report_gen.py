"""
Report generation — feed aggregated scores to qwen-plus, generate Markdown diagnostic report.

Input: results_collection's aggregated + dim catalog (domain / display name).
Organize data locally into compact text (per-dim mean score table + per-sample detailed scores
+ failures/skipped list), then hand to LLM to write an insightful report.
If LLM fails, fall back to plain data Markdown to ensure there is always output.
"""
from __future__ import annotations

import json

from Agent.core.llm_client import (
    AGENT_ROOT,
    CONFIG,
    DIM_CATALOG,
    get_client,
)
from Agent.core.state import RunContext

_REPORT_PROMPT = AGENT_ROOT / "core" / "prompts" / "report.txt"
_CATALOG = {d["name"]: d for d in DIM_CATALOG}


def _build_data_block(
    aggregated: dict,
    selection_meta: dict | None,
    comparison_summary: dict | None,
) -> str:
    """Organize aggregated into compact text for feeding to LLM."""
    per_dim = aggregated["per_dim"]
    per_sample = aggregated["per_sample"]
    failures = aggregated["failures"]

    lines: list[str] = []
    lines.append("## Per-dimension mean scores (domain | dim | n | mean[0-1])")
    by_domain: dict[str, list] = {}
    for dim, info in per_dim.items():
        dom = _CATALOG.get(dim, {}).get("domain", "?")
        by_domain.setdefault(dom, []).append((dim, info))
    for dom in sorted(by_domain):
        lines.append(f"\n### domain: {dom}")
        for dim, info in sorted(by_domain[dom]):
            mean = info["mean"]
            raw_mean = info.get("raw_mean")
            variant = info.get("variant", "default")
            mean_s = f"{mean:.3f}" if mean is not None else "—(no score)"
            raw_s = f" raw_mean={raw_mean:.3f}" if raw_mean is not None else ""
            ver_s = f" variant={variant}" if variant != "default" else ""
            lines.append(f"- {dim}{ver_s} n={info['n']} mean={mean_s}{raw_s} status={info['status']}")

    lines.append("\n## Per-sample scores")
    for sid in sorted(per_sample):
        pairs = ", ".join(f"{d}={v:.2f}" for d, v in sorted(per_sample[sid].items()))
        lines.append(f"- {sid}: {pairs}")

    if failures:
        lines.append("\n## Failed / skipped dimensions")
        for fl in failures:
            lines.append(f"- {fl['dim']}: status={fl['status']} error={fl.get('error')}")

    if selection_meta:
        lines.append("\n## Routing note")
        lines.append(json.dumps(selection_meta, ensure_ascii=False))

    if comparison_summary:
        lines.append("\n## Baseline comparison")
        lines.append(json.dumps(comparison_summary, ensure_ascii=False, indent=2))

    return "\n".join(lines)


def _fallback_markdown(data_block: str) -> str:
    return (
        "# HAVE Evaluation Report (Data Version)\n\n"
        "> LLM report generation failed; raw aggregated data below.\n\n"
        + data_block + "\n"
    )


async def report_gen(aggregated: dict, run_ctx: RunContext,
                     selection_meta: dict | None = None,
                     comparison_summary: dict | None = None) -> str:
    """Generate report, write to run_ctx.report_md, return Markdown string."""
    data_block = _build_data_block(aggregated, selection_meta, comparison_summary)
    system = _REPORT_PROMPT.read_text(encoding="utf-8")

    try:
        client = get_client()
        resp = await client.chat.completions.create(
            model=CONFIG.get("report_model", CONFIG["qwen_plus_model"]),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content":
                 "Below is evaluation data; please write a diagnostic report based on it:\n\n" + data_block},
            ],
        )
        md = (resp.choices[0].message.content or "").strip()
        if not md:
            md = _fallback_markdown(data_block)
    except Exception as e:
        md = _fallback_markdown(data_block + f"\n\n(LLM error: {type(e).__name__}: {e})")

    run_ctx.report_md.write_text(md, encoding="utf-8")
    return md
