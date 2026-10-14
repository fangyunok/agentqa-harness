"""agentqa CLI: run a suite and emit a report."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from .adapters.function import ReferenceAgent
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
    if args.command != "run":
        parser.error("only 'run' is supported in v0.1")
        return 2

    adapter = _resolve_adapter(args.agent)
    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"suite not found: {suite_path}", file=sys.stderr)
        return 2

    import asyncio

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
    # Exit non-zero on failure so the command works as a CI gate
    return 0 if summary.get("pass_rate", 0) == 1.0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
