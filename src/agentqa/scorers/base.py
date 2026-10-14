"""Scorer protocol and registry."""
from __future__ import annotations

from typing import Callable, Iterable

from ..core import Case, Score, Trajectory

Scorer = Callable[[Case, Trajectory], Score]


class ScorerRegistry:
    """A named collection of scorers. Look up by string in Case.scoring."""

    def __init__(self, scorers: Iterable[tuple[str, Scorer]] | None = None) -> None:
        self._scorers: dict[str, Scorer] = {}
        if scorers:
            for name, fn in scorers:
                self.register(name, fn)

    def register(self, name: str, fn: Scorer) -> None:
        if name in self._scorers:
            raise ValueError(f"scorer already registered: {name}")
        self._scorers[name] = fn

    def get(self, name: str) -> Scorer:
        if name not in self._scorers:
            raise KeyError(f"unknown scorer: {name!r}. known: {sorted(self._scorers)}")
        return self._scorers[name]

    def run(self, case: Case, trajectory: Trajectory) -> list[Score]:
        scores: list[Score] = []
        for name in case.scoring:
            scores.append(self.get(name)(case, trajectory))
        return scores

    def names(self) -> list[str]:
        return sorted(self._scorers)


def default_registry() -> ScorerRegistry:
    """The built-in registry with all the scorers shipped in this package."""
    from . import rule, tool, trajectory, cost, latency, judge

    reg = ScorerRegistry()
    for module in (rule, tool, trajectory, cost, latency, judge):
        for name in module.__all__:
            reg.register(name, getattr(module, name))
    return reg