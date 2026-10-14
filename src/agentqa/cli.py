"""agentqa CLI: run a suite, or compare two reports."""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

from .adapters.function import ReferenceAgent
from .compare import compare_reports, render_markdown
from .core import GoldenBaseline
from .runner import run_suite, write_report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentqa",
        description="Agent evaluation harness",
    )
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run an evaluation suite against an agent")
    run.add_argument("--suite", required=True, help="JSONL file or directory of JSONL files")
    run.add_argument(
        "--agent",
        default="ref:deterministic",
        help=(
            "Adapter spec. Built-ins: 'ref:deterministic' (always passes), "
            "'ref:flaky' (~60%% pass rate to demonstrate the harness). "
            "Or 'module.path:attr' to import a FunctionAdapter."
        ),
    )
    run.add_argument("--output", default="report.json", help="Where to write the JSON report")
    run.add_argument(
        "--case",
        action="append",
        default=None,
        help="Only run the case with this id (repeatable)",
    )
    run.add_argument("--progress", action="store_true", help="Print per-case results")
    run.add_argument(
        "--pin-baseline",
        default=None,
        metavar="PATH",
        help="If set, save the resulting report to PATH as GoldenBaseline.",
    )

    cmp = sub.add_parser("compare", help="Compare a candidate report against a pinned baseline")
    cmp.add_argument("--baseline", required=True, help="Path to GoldenBaseline JSON")
    cmp.add_argument("--candidate", required=True, help="Path to candidate RunReport JSON")
    cmp.add_argument(
        "--output-json",
        default="comparison.json",
        help="Where to write the RunComparison JSON",
    )
    cmp.add_argument(
        "--output-md",
        default=None,
        help="Where to write the Markdown summary (PR comment)",
    )
    cmp.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any scorer regressed")
    cmp.add_argument("--n-resamples", type=int, default=1000, help="Bootstrap iterations")
    cmp.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed")

    return p


def _resolve_adapter(spec: str):
    if spec.startswith("ref:"):
        which = spec.split(":", 1)[1]
        if which == "deterministic":
            return ReferenceAgent.deterministic()
        if which == "flaky":
            return ReferenceAgent.flaky()
        raise SystemExit(f"unknown reference agent: {which!r}")
    if ":" not in spec:
        raise SystemExit(
            f"--agent must be 'ref:<name>' or 'module.path:attr', got {spec!r}"
        )
    mod_name, attr = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr)
    if callable(obj):
        return obj
    if hasattr(obj, "name") and hasattr(obj, "version") and hasattr(obj, "run"):
        return obj
    raise SystemExit(
        f"resolved {spec!r} but it is not a FunctionAdapter / AgentAdapter / factory"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "compare":
        return _cmd_compare(args)
    if args.command != "run":
        parser.error(f"unsupported command: {args.command}")
        return 2

    adapter = _resolve_adapter(args.agent)
    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"suite not found: {suite_path}", file=sys.stderr)
        return 2

    report = asyncio.run(
        run_suite(
            suite_path=suite_path,
            adapter=adapter,
            case_filter=args.case,
            progress=args.progress,
        )
    )
    out = write_report(report, args.output)
    summary = report.summary
    print(
        f"\n{adapter.name}@{adapter.version}: "
        f"{int(summary['passed'])}/{int(summary['case_count'])} cases passed "
        f"({summary['pass_rate']:.0%})  -> {out}"
    )
    by = summary.get("scorers", {})
    if by:
        print("per-scorer pass rate:")
        for name, stats in by.items():
            print(f"  {name:<32} {stats['pass_rate']:>5.0%}  (n={int(stats['count'])})")
    if args.pin_baseline:
        import time
        baseline = GoldenBaseline.from_report(
            report,
            name=Path(args.pin_baseline).stem,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        baseline.save(args.pin_baseline)
        print(f"pinned baseline: {args.pin_baseline} ({len(baseline.cases)} cases)")
    # Exit non-zero on failure so the command works as a CI gate
    return 0 if summary.get("pass_rate", 0) == 1.0 else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = GoldenBaseline.load(args.baseline)
    cand_data = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    # Reconstruct just enough to call compare_reports (we only need case_scores)
    from .core import CaseScore

    cand_scores = [CaseScore.model_validate(c) for c in cand_data.get("cases", [])]
    baseline_scores = [
        CaseScore(
            case_id=bc.case_id,
            scores=[],
            aggregate=bc.aggregate,
            passed=bc.passed,
            trajectory_digest=bc.trajectory_digest,
            agent_name=baseline.agent_name,
            agent_version=baseline.agent_version,
        )
        for bc in baseline.cases
    ]
    # We can't replay per-scorer verdicts from the baseline alone, so attach
    # synthetic 0/1 Score entries from the baseline's stored scorer_passed map.
    from .core import Score

    rebuilt_baseline: list[CaseScore] = []
    for cs, bc in zip(baseline_scores, baseline.cases):
        scores = [
            Score(key=k, value=float(v), passed=bool(v), detail="(from baseline)")
            for k, v in bc.scorer_passed.items()
        ]
        rebuilt_baseline.append(
            CaseScore(
                case_id=cs.case_id,
                scores=scores,
                aggregate=cs.aggregate,
                passed=cs.passed,
                trajectory_digest=cs.trajectory_digest,
                agent_name=cs.agent_name,
                agent_version=cs.agent_version,
            )
        )

    comparison = compare_reports(
        baseline_cases=rebuilt_baseline,
        candidate_cases=cand_scores,
        baseline_label=baseline.name,
        candidate_label=Path(args.candidate).stem,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    Path(args.output_json).write_text(
        json.dumps(comparison.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md = render_markdown(comparison)
    print(md)
    if args.output_md:
        Path(args.output_md).write_text(md, encoding="utf-8")
    if args.fail_on_regression:
        any_regressed = any(s.verdict() == "regressed" for s in comparison.scorers)
        if any_regressed or comparison.flipped_to_fail:
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
