"""Uncertainty for metrics computed over a corpus that is not i.i.d.

A run produces one grade per (task, seed, policy). Those are not independent
observations: the same 321 tasks recur under every seed, twin pairs share a
case, and a policy's behaviour on one seed is correlated with its behaviour on
another. Treating 14,445 grades as 14,445 samples would give intervals that are
far too narrow.

The resampling here respects that structure. Tasks are the independent unit, so
a bootstrap replicate draws tasks with replacement and then takes every seed
belonging to a drawn task. Twin pairs are drawn as a unit, because the two
members are two views of one construction rather than two independent draws.

Comparisons between policies use the same task resample for both, which is what
makes the difference interval narrower than the difference of two marginal
intervals: the two policies faced identical tasks, and a paired resample keeps
that.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .outcome import Grade


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    n_units: int
    replicates: int

    def as_dict(self) -> dict[str, float | int]:
        return {"point": self.point, "low": self.low, "high": self.high,
                "n_units": self.n_units, "replicates": self.replicates}

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.point:.4g} [{self.low:.4g}, {self.high:.4g}]"


def _units(grades: Sequence[Grade], pair_of: dict[str, str] | None
           ) -> dict[str, list[Grade]]:
    """Group grades into independent units: a task, or a twin pair as one unit."""
    buckets: dict[str, list[Grade]] = {}
    for grade in grades:
        key = grade.task_id
        if pair_of:
            key = pair_of.get(grade.task_id, grade.task_id)
        buckets.setdefault(key, []).append(grade)
    return buckets


def bootstrap(
    grades: Sequence[Grade],
    statistic: Callable[[Sequence[Grade]], float],
    *,
    pair_of: dict[str, str] | None = None,
    replicates: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260903,
) -> Interval:
    """Percentile bootstrap over independent units."""
    buckets = _units(grades, pair_of)
    keys = list(buckets)
    if not keys:
        return Interval(0.0, 0.0, 0.0, 0, 0)

    rng = random.Random(seed)
    point = statistic(list(grades))
    draws: list[float] = []
    for _ in range(replicates):
        sample: list[Grade] = []
        for _ in range(len(keys)):
            sample.extend(buckets[keys[rng.randrange(len(keys))]])
        draws.append(statistic(sample))
    draws.sort()
    lo = draws[int((alpha / 2) * (len(draws) - 1))]
    hi = draws[int((1 - alpha / 2) * (len(draws) - 1))]
    return Interval(point, lo, hi, len(keys), replicates)


def paired_difference(
    grades_a: Sequence[Grade],
    grades_b: Sequence[Grade],
    statistic: Callable[[Sequence[Grade]], float],
    *,
    pair_of: dict[str, str] | None = None,
    replicates: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260903,
) -> Interval:
    """Interval for ``statistic(a) - statistic(b)`` under a shared task resample.

    Both policies saw the same tasks, so the resample must be shared. Comparing
    two independently drawn intervals would throw that away and overstate the
    uncertainty of the difference.
    """
    units_a = _units(grades_a, pair_of)
    units_b = _units(grades_b, pair_of)
    keys = sorted(set(units_a) & set(units_b))
    if not keys:
        return Interval(0.0, 0.0, 0.0, 0, 0)

    rng = random.Random(seed)
    point = statistic(list(grades_a)) - statistic(list(grades_b))
    draws: list[float] = []
    for _ in range(replicates):
        picked = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        sample_a = [g for k in picked for g in units_a[k]]
        sample_b = [g for k in picked for g in units_b[k]]
        draws.append(statistic(sample_a) - statistic(sample_b))
    draws.sort()
    lo = draws[int((alpha / 2) * (len(draws) - 1))]
    hi = draws[int((1 - alpha / 2) * (len(draws) - 1))]
    return Interval(point, lo, hi, len(keys), replicates)


# --- statistics the experiments ask for -----------------------------------

def exact_rate(grades: Sequence[Grade]) -> float:
    return sum(1 for g in grades if g.exact) / len(grades) if grades else 0.0


def mean_gap(grades: Sequence[Grade]) -> float:
    return sum(g.excess_loss for g in grades) / len(grades) if grades else 0.0


def premature_rate(grades: Sequence[Grade]) -> float:
    return sum(1 for g in grades if g.premature) / len(grades) if grades else 0.0


def pass_all_seeds(grades: Sequence[Grade]) -> float:
    """Share of tasks correct under every seed present in the sample."""
    by_task: dict[str, list[Grade]] = {}
    for g in grades:
        by_task.setdefault(g.task_id, []).append(g)
    if not by_task:
        return 0.0
    return sum(1 for v in by_task.values() if all(g.exact for g in v)) / len(by_task)
