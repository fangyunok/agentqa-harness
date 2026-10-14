"""Paired bootstrap CI for regression detection between two runs.

The same Cas(e) is evaluated under both baseline and candidate. We compute the
per-case pass-rate difference, then resample N times with replacement to get a
95% confidence interval. If the CI excludes zero, the change is significant.

For per-scorer comparisons we do the same on the per-scorer 0/1 score arrays.
"""
from __future__ import annotations

import random
from typing import Sequence


def _mean_diff_paired(
    baseline: Sequence[float],
    candidate: Sequence[float],
    rng: random.Random,
    n_resamples: int = 1000,
    ci: float = 0.95,
) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci_low, ci_high, mean_diff_observed).

    The mean diff is the average of (candidate - baseline) across resampled pairs.
    The CI is the percentile method on the resampled diffs.
    The observed diff is the un-bagged mean diff for reporting.
    """
    if not baseline or len(baseline) != len(candidate):
        return 0.0, 0.0, 0.0, 0.0
    n = len(baseline)
    diffs_observed = [c - b for c, b in zip(candidate, baseline)]
    observed = sum(diffs_observed) / n
    resampled: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        d = sum(diffs_observed[i] for i in idxs) / n
        resampled.append(d)
    resampled.sort()
    lo_idx = int((1 - ci) / 2 * n_resamples)
    hi_idx = int((1 + ci) / 2 * n_resamples) - 1
    return observed, resampled[lo_idx], resampled[hi_idx], observed


def paired_bootstrap(
    baseline_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap CI on (candidate - baseline).

    Returns dict with keys: diff, ci_low, ci_high, n, significant.
    """
    if len(baseline_values) != len(candidate_values):
        raise ValueError(
            f"length mismatch: baseline={len(baseline_values)} candidate={len(candidate_values)}"
        )
    if not baseline_values:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "significant": False}
    rng = random.Random(seed)
    observed, lo_p, hi_p, _ = _mean_diff_paired(
        list(baseline_values),
        list(candidate_values),
        rng,
        n_resamples=n_resamples,
        ci=ci,
    )
    # Significant iff the CI excludes zero.
    significant = (lo_p > 0) or (hi_p < 0)
    return {
        "diff": float(observed),
        "ci_low": float(lo_p),
        "ci_high": float(hi_p),
        "n": float(len(baseline_values)),
        "significant": bool(significant),
    }