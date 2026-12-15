"""
Dimension Selection tool — call qwen-plus to do final routing selection.

Input: sample (any object with .prompt_id / .type / .prompt) + recognition (omni output)
Output: {selected_dims: [{dim, reason}], skipped_dims: [{dim, reason}], ...}
"""
from __future__ import annotations

import json
from pathlib import Path

from Agent.core.llm_client import (
    AGENT_ROOT,
    CONFIG,
    DIM_CATALOG,
    get_client,
    render_dim_catalog_for_prompt,
)
from Agent.tools.video_recognition import _parse_json_loose


SELECTION_PROMPT_PATH = AGENT_ROOT / "core" / "prompts" / "selection.txt"

ALL_DIM_NAMES: list[str] = [d["name"] for d in DIM_CATALOG]


def _build_selection_system() -> str:
    template = SELECTION_PROMPT_PATH.read_text(encoding="utf-8")
    return template.replace("{dim_catalog}", render_dim_catalog_for_prompt())


def _build_selection_user(sample, recognition: dict) -> str:
    """Construct user message: present prompt / image / recognition, let qwen-plus make decision."""
    lines: list[str] = []
    lines.append(f"Sample id: {sample.prompt_id}  ({sample.type})")
    lines.append("")
    lines.append("Generation prompt:")
    lines.append(sample.prompt)
    lines.append("")
    if recognition.get("image_caption"):
        lines.append("Reference image description (image-to-video task):")
        lines.append(recognition["image_caption"])
        lines.append("")
    lines.append("--- Video recognition report ---")
    lines.append("caption:")
    lines.append(recognition.get("caption", ""))
    lines.append("")
    lines.append("tags:")
    lines.append(json.dumps(recognition.get("tags", {}), ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("suggested_dims (vision model initial guess — over-selects, use as hint only):")
    lines.append(json.dumps(recognition.get("suggested_dims", []), ensure_ascii=False))
    lines.append("")
    lines.append("Now produce the JSON routing decision per the system instructions.")
    return "\n".join(lines)


def _validate_selection(parsed: dict, tags: dict) -> tuple[bool, str]:
    """Do goal-completion check on LLM output. Return (ok, failure_reason).

    Validation items:
      (a) coverage: 25 dimensions appear exactly once
      (b) hard-rule consistency: Tier 1/2 rules must not be violated
    """
    # (a) coverage
    selected = {x.get("dim") for x in parsed.get("selected_dims", []) if x.get("dim")}
    skipped = {x.get("dim") for x in parsed.get("skipped_dims", []) if x.get("dim")}
    all_seen = selected | skipped
    expected = set(ALL_DIM_NAMES)
    if all_seen != expected:
        missing = expected - all_seen
        extra = all_seen - expected
        return False, f"coverage error: missing={sorted(missing)} extra={sorted(extra)}"
    if selected & skipped:
        dup = sorted(selected & skipped)
        return False, f"dim appears in both selected and skipped: {dup}"

    # (b) hard-rule consistency vs Stage 1 tags
    if tags.get("has_speech") is False:
        for dim in ("lip_synchronization", "speech_clarity", "naturalness", "purity", "stability"):
            if dim in selected:
                return False, f"rule violation: tags.has_speech=false but '{dim}' selected"
    if tags.get("has_visible_face") is False:
        if "lip_synchronization" in selected:
            return False, "rule violation: tags.has_visible_face=false but 'lip_synchronization' selected"
    shot_count = tags.get("shot_count_estimate")
    if isinstance(shot_count, int) and shot_count < 2:
        if "multi_shot_consistency" in selected:
            return False, f"rule violation: shot_count_estimate={shot_count} but 'multi_shot_consistency' selected"

    return True, ""


async def dimension_selection(sample, recognition: dict, max_retries: int = 3) -> dict:
    """
    Goal-directed agent loop:
      Stage 2 calls qwen-plus → validates output → if failed, feedback failure reason
      to model for retry, up to max_retries rounds. Each retry appends the assistant
      output from the previous round + user-side failure feedback to messages;
      the model converges to compliant results within multi-round context.

    Returns: {
        "selected_dims": [{"dim": str, "reason": str}, ...],
        "skipped_dims":  [{"dim": str, "reason": str}, ...],
        "raw_text": str,            # last attempt's raw text
        "parse_ok": bool,           # whether last round JSON could be parsed
        "coverage_ok": bool,        # whether last round covers 25 dimensions
        "validation_ok": bool,      # whether last round passed complete goal check
        "attempts": list[dict],     # each round {n, elapsed, failure} for audit / report
        "elapsed_sec": float,       # cumulative elapsed time
    }
    """
    import time

    client = get_client()
    system = _build_selection_system()
    user = _build_selection_user(sample, recognition)
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    tags = recognition.get("tags", {}) or {}
    attempts: list[dict] = []
    raw = ""
    parsed: dict | None = None

    for n in range(1, max_retries + 2):  # 1 normal attempt + max_retries retry attempts
        t0 = time.monotonic()
        resp = await client.chat.completions.create(
            model=CONFIG["qwen_plus_model"],
            messages=messages,
        )
        elapsed = time.monotonic() - t0
        raw = resp.choices[0].message.content or ""
        parsed = _parse_json_loose(raw)

        # Failure mode 1: JSON parsing failed
        if parsed is None:
            failure = "JSON parse failed"
            attempts.append({"n": n, "elapsed": elapsed, "failure": failure})
            if n <= max_retries:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content":
                    f"Your previous response failed: {failure}. "
                    "Please respond with ONLY valid JSON matching the specified schema, no prose, no markdown fences."})
                continue
            # Exhausted retries, return failure result
            return {
                "selected_dims": [], "skipped_dims": [],
                "raw_text": raw,
                "parse_ok": False, "coverage_ok": False, "validation_ok": False,
                "attempts": attempts,
                "elapsed_sec": sum(a["elapsed"] for a in attempts),
            }

        # Failure modes 2/3: coverage / rule violation
        ok, failure = _validate_selection(parsed, tags)
        attempts.append({"n": n, "elapsed": elapsed, "failure": None if ok else failure})

        if ok:
            return {
                "selected_dims": parsed.get("selected_dims", []) or [],
                "skipped_dims": parsed.get("skipped_dims", []) or [],
                "raw_text": raw,
                "parse_ok": True, "coverage_ok": True, "validation_ok": True,
                "attempts": attempts,
                "elapsed_sec": sum(a["elapsed"] for a in attempts),
            }

        if n <= max_retries:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                f"Your previous response failed validation: {failure}. "
                "Re-emit the COMPLETE JSON with all 25 dimensions, fixing this specific issue. "
                "Respect Tier 1/2/3 rules strictly."})

    # Exhausted retries but still failed
    selected = parsed.get("selected_dims", []) or [] if parsed else []
    skipped = parsed.get("skipped_dims", []) or [] if parsed else []
    return {
        "selected_dims": selected,
        "skipped_dims": skipped,
        "raw_text": raw,
        "parse_ok": True, "coverage_ok": True, "validation_ok": False,
        "attempts": attempts,
        "elapsed_sec": sum(a["elapsed"] for a in attempts),
    }
