"""Tests for paired bootstrap CI."""
from __future__ import annotations

from agentqa.stats import paired_bootstrap


def test_paired_bootstrap_detects_clear_regression() -> None:
    baseline = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    candidate = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    out = paired_bootstrap(baseline, candidate, n_resamples=500, seed=42)
    assert abs(out["diff"] - (-1.0)) < 1e-9
    assert out["significant"] is True
    assert out["ci_high"] < 0  # CI does not include zero
    assert out["ci_low"] < 0


def test_paired_bootstrap_detects_clear_improvement() -> None:
    baseline = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    candidate = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    out = paired_bootstrap(baseline, candidate, n_resamples=500, seed=42)
    assert out["diff"] == 1.0
    assert out["significant"] is True
    assert out["ci_low"] > 0


def test_paired_bootstrap_returns_zero_diff_when_identical() -> None:
    v = [1.0, 0.0, 1.0, 0.0, 1.0]
    out = paired_bootstrap(v, v, n_resamples=200, seed=0)
    assert abs(out["diff"]) < 1e-9
    assert out["ci_low"] is not None and out["ci_high"] is not None


def test_paired_bootstrap_raises_on_length_mismatch() -> None:
    try:
        paired_bootstrap([1.0], [1.0, 0.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")