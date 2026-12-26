"""
Score normalization — runs HAVE's Min-Max normalization (get_max_min_norm.py)
after Phase B evaluator execution completes, normalizing meaningful numerical
scores across all valid samples of each evaluated dimension.

Supports both equal-score / single-sample handling modes:
  - "keep" (DEFAULT): When a dimension has only 1 valid sample or all valid
    samples share the same score (max == min), keep original scores unchanged.
  - "normalize": Map equal/single-sample scores to equal_value (default: 0.5).

For each evaluated dimension:
  1. Reads raw/<dim>/score_batch.txt (if present) via HAVE/get_max_min_norm.py
     and writes normalized output to raw_norm/<dim>/score_batch.txt.
  2. Preserves raw scores in r["raw_scores"] and updates r["scores"] with the
     Min-Max normalized scores + attaches r["norm_stats"].
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Literal

from Agent.core.llm_client import CONFIG
from Agent.core.state import RunContext
from Agent.registry.adapters import ADAPTERS, HAVE_ROOT
from Agent.tools.script_execution import LIST_NAME

EqualMode = Literal["keep", "normalize"]


def _have_root() -> Path:
    cfg = CONFIG.get("have_root")
    return Path(cfg) if cfg else HAVE_ROOT


def _load_have_norm_module():
    norm_script = _have_root() / "get_max_min_norm.py"
    spec = importlib.util.spec_from_file_location("have_get_max_min_norm", norm_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load normalization module from {norm_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_normalization(
    exec_results: list[dict],
    run_ctx: RunContext,
    *,
    equal_mode: EqualMode = "keep",
    equal_value: float = 0.5,
) -> list[dict]:
    """
    Run Min-Max normalization on per-dimension evaluation results in-place and
    write normalized per-dimension files under runs/<ts>/raw_norm/<dim>/.
    """
    norm_mod = _load_have_norm_module()
    score_filename = f"score_{LIST_NAME}.txt"

    for r in exec_results:
        dim = r["dim"]
        raw_scores = dict(r.get("raw_scores") if r.get("raw_scores") is not None else (r.get("scores") or {}))
        r["raw_scores"] = raw_scores

        if r.get("status") != "ok":
            r["scores"] = {}
            r["norm_stats"] = {
                "n_valid": 0,
                "min": None,
                "max": None,
                "range": None,
                "equal_mode": equal_mode,
                "action": "empty",
            }
            continue

        adapter = ADAPTERS.get(dim)
        vspec = None
        if adapter is not None and adapter.status == "OK":
            vname = r.get("variant")
            vspec = adapter.variant(vname if vname in adapter.variants else None)

        raw_file = run_ctx.run_dir / "raw" / dim / score_filename
        norm_dir = run_ctx.raw_norm(dim)

        if raw_file.is_file():
            proc = norm_mod.process_score_dir(
                raw_file.parent,
                norm_dir=norm_dir,
                score_column=(vspec.score_column if vspec else None),
                dim_name=dim,
                equal_mode=equal_mode,
                equal_value=equal_value,
                verbose=False,
            )
            stem2id = r.get("stem_to_id") or {}
            by_stem = (proc or {}).get("files", {}).get(score_filename, {})
            if stem2id:
                norm_scores = {
                    stem2id[stem]: sc for stem, sc in by_stem.items() if stem in stem2id
                }
            else:
                norm_scores = dict(by_stem)
            r["scores"] = norm_scores
            r["norm_stats"] = (proc or {}).get("stats", {})
        else:
            # Fallback for in-memory scores (e.g. unit tests without raw/ files)
            valid_items = [
                (sid, float(val))
                for sid, val in raw_scores.items()
                if val is not None and norm_mod.is_meaningful_score(float(val), dim)
            ]
            r["raw_scores"] = {sid: val for sid, val in valid_items}
            norm_vals, stats = norm_mod.minmax_normalize_values(
                [val for _, val in valid_items],
                equal_mode=equal_mode,
                equal_value=equal_value,
            )
            norm_scores = {
                sid: nv for (sid, _), nv in zip(valid_items, norm_vals)
            }
            r["scores"] = norm_scores
            r["norm_stats"] = stats

            out_lines = ["video,score,video_path"]
            for sid, nv in sorted(norm_scores.items()):
                out_lines.append(f"{sid},{nv:.6f},")
            out_lines.append("")
            if norm_vals:
                avg_val = float(sum(norm_vals) / len(norm_vals))
                out_lines.append(
                    f"ALL_VIDEOS_AVG_SCORE = {avg_val:.6f} (n={len(norm_vals)})"
                )
            else:
                out_lines.append("ALL_VIDEOS_AVG_SCORE = none")
            (norm_dir / score_filename).write_text(
                "\n".join(out_lines) + "\n", encoding="utf-8"
            )

    return exec_results
