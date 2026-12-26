"""
DashScope OpenAI-compatible client + config + dimension catalog loading.

On module load:
  - Read DASHSCOPE_API_KEY from agent/.env
  - Read model/timeout/concurrency from agent/config.yaml
  - Read 25-dimensional metadata from agent/registry/dimensions.yaml

Usage:
  from Agent.core.llm_client import get_client, CONFIG, DIM_CATALOG
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import AsyncOpenAI


AGENT_ROOT = Path(__file__).resolve().parents[1]

# Load .env at startup (if not present no error is raised, but get_client will fail with KeyError)
load_dotenv(AGENT_ROOT / ".env")

with open(AGENT_ROOT / "config.yaml", encoding="utf-8") as _f:
    CONFIG: dict = yaml.safe_load(_f)

with open(AGENT_ROOT / "registry" / "dimensions.yaml", encoding="utf-8") as _f:
    DIM_CATALOG: list[dict] = yaml.safe_load(_f)["dimensions"]


def _is_unfilled(val: str) -> bool:
    v = val.strip()
    return (not v) or (v.startswith("your_") and v.endswith("_here"))


@lru_cache(maxsize=1)
def get_client() -> AsyncOpenAI:
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if _is_unfilled(api_key):
        raise RuntimeError("Please set DASHSCOPE_API_KEY in Agent/.env")
    base_url = (
        os.environ.get("DASHSCOPE_BASE_URL")
        or CONFIG.get("dashscope_base_url")
        or ""
    ).strip()
    if _is_unfilled(base_url):
        base_url = ""
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=CONFIG["request_timeout_sec"],
    )


def render_dim_catalog_for_prompt() -> str:
    """
    Render the 25-dimensional catalog into a string for LLM prompts:
      - <name> (<display_name>, <domain>): <applies_when one-liner>
    """
    lines: list[str] = []
    for d in DIM_CATALOG:
        applies = " ".join(d["applies_when"].split())  # fold to single line
        lines.append(
            f"- {d['name']} ({d['display_name']}, {d['domain']}): {applies}"
        )
    return "\n".join(lines)
