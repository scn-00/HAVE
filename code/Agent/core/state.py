"""
RunContext — output directory management for a single evaluate_batch run.

Layout:
  runs/<ts>/
  ├── inputs.jsonl          # input snapshot
  ├── recognition.jsonl     # per-sample video recognition results
  ├── selection.jsonl       # per-sample routing decisions
  ├── plan.json             # {dim: [sample_id]} inverted execution plan
  ├── scores.csv            # long table: sample_id, dim, variant, raw_score, score, status
  ├── report.md             # final diagnostic report
  ├── staging/<dim>/        # per-dimension prepared inputs (video list txt / shot / json)
  ├── raw/<dim>/            # script native outputs (score_<model>.txt)
  ├── raw_norm/<dim>/       # min-max normalized per-dimension outputs (score_<model>.txt)
  └── logs/<dim>.log        # per-dimension subprocess stdout/stderr
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from Agent.core.llm_client import AGENT_ROOT


@dataclass
class RunContext:
    run_dir: Path

    @classmethod
    def create(cls, ts: str | None = None) -> "RunContext":
        ts = ts or datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = AGENT_ROOT / "runs" / ts
        run_dir.mkdir(parents=True, exist_ok=True)
        return cls(run_dir=run_dir)

    # ---- Subdirectories ----
    def staging(self, dim: str) -> Path:
        p = self.run_dir / "staging" / dim
        p.mkdir(parents=True, exist_ok=True)
        return p

    def raw(self, dim: str) -> Path:
        p = self.run_dir / "raw" / dim
        p.mkdir(parents=True, exist_ok=True)
        return p

    def raw_norm(self, dim: str) -> Path:
        p = self.run_dir / "raw_norm" / dim
        p.mkdir(parents=True, exist_ok=True)
        return p

    def log_path(self, dim: str) -> Path:
        p = self.run_dir / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{dim}.log"

    @property
    def scores_csv(self) -> Path:
        return self.run_dir / "scores.csv"

    @property
    def plan_json(self) -> Path:
        return self.run_dir / "plan.json"

    @property
    def report_md(self) -> Path:
        return self.run_dir / "report.md"
