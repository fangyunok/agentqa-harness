"""Compare a baseline RunReport with a candidate RunReport.

Pairs cases by case_id (ignoring cases missing from either side), runs paired
bootstrap CIs on overall and per-scorer pass-rate arrays, and emits a
RunComparison plus a Markdown rendering.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from .core import CaseScore, RunComparison, ScorerComparison
from .stats import paired_bootstrap


def _index_by_case(scores: Iterable[CaseScore]) -> dict[str, CaseScore]:
    return {cs.case_id: cs for cs in scores}


def compare_reports(
    baseline_cases: list[CaseScore],
    candidate_cases: list[CaseScore],
    *,
    baseline_label: str,
    candidate_label: str,
    n_resamples: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> RunComparison:
    """Pair cases by case_id and run a paired bootstrap on pass rates.

    The overall metric uses common cases. A scorer's CI uses the subset of
    those cases with that scorer present in both reports.
    """
    b = _index_by_case(baseline_cases)
    c = _index_by_case(candidate_cases)
    common = sorted(set(b) & set(c))
    only_b = sorted(set(b) - set(c))
    only_c = sorted(set(c) - set(b))

    if not common:
        return RunComparison(
            baseline_name=baseline_label,
            candidate_name=candidate_label,
            n_cases=0,
            baseline_pass_rate=0.0,
            candidate_pass_rate=0.0,
            diff=0.0,
            ci_low=0.0,
            ci_high=0.0,
            significant=False,
            notes=["no cases paired; check suite_path matches"],
        )

    # Per-case rollup: 1.0 when ALL scorers passed, 0.0 otherwise.
    b_pass = [1.0 if b[k].passed else 0.0 for k in common]
    c_pass = [1.0 if c[k].passed else 0.0 for k in common]
    overall = paired_bootstrap(
        b_pass, c_pass, n_resamples=n_resamples, seed=seed, ci=ci
    )

    # Pair within each case before grouping by scorer. Equal-length arrays
    # filtered independently can silently compare scores from different cases.
    pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)
    unpaired: Counter[str] = Counter()
    for case_id in common:
        before = {s.key: float(s.passed) for s in b[case_id].scores}
        after = {s.key: float(s.passed) for s in c[case_id].scores}
        unpaired.update(before.keys() ^ after.keys())
        for key in before.keys() & after.keys():
            pairs[key].append((before[key], after[key]))

    scorer_rows: list[ScorerComparison] = []
    for k in sorted(pairs):
        b_arr, c_arr = zip(*pairs[k])
        stats = paired_bootstrap(b_arr, c_arr, n_resamples=n_resamples, seed=seed, ci=ci)
        n_pairs = len(b_arr)
        scorer_rows.append(
            ScorerComparison(
                scorer_key=k,
                baseline_pass_rate=sum(b_arr) / n_pairs if n_pairs else 0.0,
                candidate_pass_rate=sum(c_arr) / n_pairs if n_pairs else 0.0,
                diff=float(stats["diff"]),
                ci_low=float(stats["ci_low"]),
                ci_high=float(stats["ci_high"]),
                n_pairs=n_pairs,
                significant=bool(stats["significant"]),
            )
        )

    flipped_to_fail = [k for k in common if b[k].passed and not c[k].passed]
    flipped_to_pass = [k for k in common if not b[k].passed and c[k].passed]

    notes: list[str] = []
    if only_b:
        notes.append(f"{len(only_b)} cases only in baseline: {only_b[:5]}")
    if only_c:
        notes.append(f"{len(only_c)} cases only in candidate: {only_c[:5]}")
    for key, count in sorted(unpaired.items()):
        notes.append(f"{key}: excluded {count} unpaired scores on common cases")

    return RunComparison(
        baseline_name=baseline_label,
        candidate_name=candidate_label,
        n_cases=len(common),
        baseline_pass_rate=sum(b_pass) / len(b_pass) if b_pass else 0.0,
        candidate_pass_rate=sum(c_pass) / len(c_pass) if c_pass else 0.0,
        diff=float(overall["diff"]),
        ci_low=float(overall["ci_low"]),
        ci_high=float(overall["ci_high"]),
        significant=bool(overall["significant"]),
        scorers=scorer_rows,
        flipped_to_fail=flipped_to_fail,
        flipped_to_pass=flipped_to_pass,
        notes=notes,
    )


def render_markdown(cmp: RunComparison) -> str:
    """Render a comparison as a Markdown summary suitable for a PR comment."""
    lines: list[str] = []
    lines.append("# Agent run comparison")
    lines.append("")
    lines.append(f"- baseline: `{cmp.baseline_name}`")
    lines.append(f"- candidate: `{cmp.candidate_name}`")
    lines.append(f"- paired cases: **{cmp.n_cases}**")
    lines.append("")
    sig = "✅ significant" if cmp.significant else "⚪ not significant"
    direction = "↑" if cmp.diff > 0 else ("↓" if cmp.diff < 0 else "·")
    lines.append(
        "## Overall pass rate  "
        f"`{cmp.baseline_pass_rate:.1%}` → `{cmp.candidate_pass_rate:.1%}`  "
        f"Δ = `{cmp.diff:+.1%}` "
        f"(95% CI [{cmp.ci_low:+.1%}, {cmp.ci_high:+.1%}]) {direction}  {sig}"
    )
    lines.append("")
    lines.append("## Per-scorer")
    lines.append("")
    lines.append("| scorer | pairs | baseline | candidate | Δ | 95% CI | verdict |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in cmp.scorers:
        v = row.verdict()
        marker = {"no-change": "·", "improved": "✅", "regressed": "❌"}.get(v, "·")
        lines.append(
            f"| `{row.scorer_key}` "
            f"| {row.n_pairs} "
            f"| {row.baseline_pass_rate:.1%} "
            f"| {row.candidate_pass_rate:.1%} "
            f"| {row.diff:+.1%} "
            f"| [{row.ci_low:+.1%}, {row.ci_high:+.1%}] "
            f"| {marker} {v} |"
        )
    lines.append("")
    if cmp.flipped_to_fail:
        lines.append(f"### ❌ Flipped to fail ({len(cmp.flipped_to_fail)})")
        for cid in cmp.flipped_to_fail:
            lines.append(f"- `{cid}`")
        lines.append("")
    if cmp.flipped_to_pass:
        lines.append(f"### ✅ Newly passing ({len(cmp.flipped_to_pass)})")
        for cid in cmp.flipped_to_pass:
            lines.append(f"- `{cid}`")
        lines.append("")
    if cmp.notes:
        lines.append("### Notes")
        for n in cmp.notes:
            lines.append(f"- {n}")
        lines.append("")
    return "\n".join(lines)
