"""Runner: drive the agent through a suite and produce a RunReport."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Iterable

from .adapters.base import AgentAdapter
from .core import Case, CaseScore, RunReport, Trajectory
from .scorers.base import ScorerRegistry, default_registry


def load_cases(path: str | Path) -> list[Case]:
    """Load cases from a JSONL file or every .jsonl under a directory."""
    p = Path(path)
    if p.is_dir():
        files: Iterable[Path] = sorted(p.glob("*.jsonl"))
    else:
        files = [p]
    cases: list[Case] = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            cases.append(Case.model_validate_json(line))
    return cases


async def run_suite(
    suite_path: str | Path,
    adapter: AgentAdapter,
    registry: ScorerRegistry | None = None,
    case_filter: list[str] | None = None,
    progress: bool = False,
) -> RunReport:
    """Run the full suite and return a RunReport."""
    reg = registry or default_registry()
    cases = load_cases(suite_path)
    if case_filter:
        wanted = set(case_filter)
        cases = [c for c in cases if c.id in wanted]
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    trajectories: list[Trajectory] = []
    case_scores: list[CaseScore] = []
    for i, case in enumerate(cases, 1):
        try:
            traj = await asyncio.wait_for(adapter.run(case), timeout=case.timeout_ms / 1000)
        except asyncio.TimeoutError:
            traj = Trajectory.failed(
                case_id=case.id,
                agent_name=adapter.name,
                agent_version=adapter.version,
                error=f"timeout after {case.timeout_ms}ms",
            )
        except Exception as e:  # noqa: BLE001 - we want to record, not crash the suite
            traj = Trajectory.failed(
                case_id=case.id,
                agent_name=adapter.name,
                agent_version=adapter.version,
                error=f"{type(e).__name__}: {e}",
            )
        trajectories.append(traj)
        scores = reg.run(case, traj)
        case_scores.append(
            CaseScore.from_scores(
                case_id=case.id,
                scores=scores,
                trajectory_digest=traj.digest(),
                agent_name=adapter.name,
                agent_version=adapter.version,
            )
        )
        if progress:
            mark = "OK " if case_scores[-1].passed else "FAIL"
            print(f"  [{i:>2}/{len(cases)}] {mark}  {case.id}  ({case_scores[-1].aggregate:.0%})")
    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    return RunReport.from_run(
        cases=cases,
        trajectories=trajectories,
        case_scores=case_scores,
        suite_path=str(suite_path),
        started_at=started_at,
        finished_at=finished_at,
    )


def write_report(report: RunReport, output_path: str | Path) -> Path:
    """Write the report as JSON. Returns the path actually written."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out
