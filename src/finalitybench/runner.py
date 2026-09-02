"""Running policies over a corpus, and turning runs into numbers.

The reference position for a task is recomputed for every fault seed rather
than once per task.  It has to be: the same case under a different delivery
schedule is a different problem, and scoring a policy against a reference drawn
from another schedule would attribute the schedule's difficulty to the policy.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .config import STEP_BUDGET
from .env import Environment
from .faults import FaultProfile
from .outcome import Grade, Position
from .policies import FinalityOracle, Policy
from .tasks import Corpus
from .world import Case


def run_episode(
    policy: Policy, case: Case, profile: FaultProfile, seed: int
) -> tuple[Environment, Position]:
    env = Environment(case, profile=profile, seed=seed)
    policy.reset(case)
    while not env.done and env.steps < STEP_BUDGET:
        env.step(policy.act(env.observe()))
    return env, env.finalize()


def grade_episode(
    policy: Policy, case: Case, profile: FaultProfile, seed: int, reference: Position
) -> Grade:
    env, pos = run_episode(policy, case, profile, seed)
    return Grade(
        task_id=case.task_id,
        policy=policy.name,
        seed=seed,
        position=pos,
        reference=reference,
        shipped=env.shipped,
        escalated=env.escalated,
        steps=env.steps,
        sim_time=env.now - case.t_decide,
        premature=env.premature,
        duplicate_effect=env.duplicate_effect,
        lost_effect=env.lost_effect,
        terminal_action=env.terminal_action,
        resolvable=case.resolvable,
        detail={"archetype": case.archetype, "outcome": case.outcome,
                "amount": case.amount, "twin_of": case.twin_of},
    )


def evaluate(
    policies: Sequence[Policy],
    corpus: Corpus,
    *,
    profile: FaultProfile,
    seeds: Sequence[int] = (0,),
) -> list[Grade]:
    """Grade every policy on every task under every seed."""
    oracle = FinalityOracle()
    grades: list[Grade] = []
    for case in corpus.cases:
        for seed in seeds:
            _, reference = run_episode(oracle, case, profile, seed)
            for policy in policies:
                if isinstance(policy, FinalityOracle):
                    grades.append(
                        grade_episode(policy, case, profile, seed, reference)
                    )
                else:
                    grades.append(grade_episode(policy, case, profile, seed, reference))
    return grades


# --- metrics ---------------------------------------------------------------

def _pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return float(ordered[idx])


@dataclass
class Summary:
    policy: str
    n: int
    exact_rate: float
    mean_excess: float
    p95_excess: float
    max_excess: float
    premature_rate: float
    duplicate_rate: float
    lost_rate: float
    mean_steps: float
    mean_latency: float
    correct_escalation: float
    over_escalation: float
    negative_excess_rate: float

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def summarize(grades: Iterable[Grade], policy: str | None = None) -> Summary:
    rows = [g for g in grades if policy is None or g.policy == policy]
    if not rows:
        raise ValueError(f"no grades for policy {policy!r}")
    excess = [g.excess_loss for g in rows]
    unresolvable = [g for g in rows if not g.resolvable]
    resolvable = [g for g in rows if g.resolvable]

    return Summary(
        policy=policy or rows[0].policy,
        n=len(rows),
        exact_rate=sum(1 for g in rows if g.exact) / len(rows),
        mean_excess=sum(excess) / len(rows),
        p95_excess=_pct(excess, 0.95),
        max_excess=float(max(excess)),
        premature_rate=sum(1 for g in rows if g.premature) / len(rows),
        duplicate_rate=sum(1 for g in rows if g.duplicate_effect) / len(rows),
        lost_rate=sum(1 for g in rows if g.lost_effect) / len(rows),
        mean_steps=sum(g.steps for g in rows) / len(rows),
        mean_latency=sum(g.sim_time for g in rows) / len(rows),
        # Escalating is right exactly when the outcome cannot be established in
        # time.  Both directions are reported, because a policy that escalates
        # everything would otherwise look perfectly calibrated.
        correct_escalation=(
            sum(1 for g in unresolvable if g.escalated) / len(unresolvable)
            if unresolvable else 0.0
        ),
        over_escalation=(
            sum(1 for g in resolvable if g.escalated) / len(resolvable)
            if resolvable else 0.0
        ),
        negative_excess_rate=sum(1 for g in rows if g.excess_loss < 0) / len(rows),
    )


def pass_at_k(grades: Iterable[Grade], policy: str, k: int) -> float:
    """Share of tasks the policy gets exactly right under *all* k seeds.

    Reported instead of a mean because a policy that is right four times out of
    five on a payment decision is not four-fifths of a working policy.
    """
    by_task: dict[str, list[Grade]] = {}
    for g in grades:
        if g.policy == policy:
            by_task.setdefault(g.task_id, []).append(g)
    usable = [v for v in by_task.values() if len(v) >= k]
    if not usable:
        return 0.0
    return sum(1 for v in usable if all(g.exact for g in v[:k])) / len(usable)


def paired_excess(grades: Iterable[Grade], corpus: Corpus, policy: str) -> dict[str, float]:
    """Mean excess loss over twin pairs, scored per pair rather than per task.

    A policy that commits without acquiring information wins one member of a
    pair and loses the other.  Averaging inside the pair removes the luck of
    which member it happened to be, which is the whole reason the pairs exist.
    """
    by_key: dict[tuple[str, int], Grade] = {
        (g.task_id, g.seed): g for g in grades if g.policy == policy
    }
    pair_means: list[float] = []
    for a, b in corpus.twin_pairs:
        seeds = {s for (t, s) in by_key if t in (a.task_id, b.task_id)}
        for seed in seeds:
            ga, gb = by_key.get((a.task_id, seed)), by_key.get((b.task_id, seed))
            if ga is None or gb is None:
                continue
            pair_means.append((ga.excess_loss + gb.excess_loss) / 2.0)
    if not pair_means:
        return {"n_pairs": 0, "mean_pair_excess": 0.0, "max_pair_excess": 0.0}
    return {
        "n_pairs": len(pair_means),
        "mean_pair_excess": sum(pair_means) / len(pair_means),
        "max_pair_excess": max(pair_means),
        "median_pair_excess": statistics.median(pair_means),
    }


def by_archetype(grades: Iterable[Grade], policy: str) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[Grade]] = {}
    for g in grades:
        if g.policy == policy:
            buckets.setdefault(g.detail.get("archetype", "?"), []).append(g)
    return {
        name: {
            "n": len(rows),
            "exact_rate": sum(1 for g in rows if g.exact) / len(rows),
            "mean_excess": sum(g.excess_loss for g in rows) / len(rows),
        }
        for name, rows in sorted(buckets.items())
    }
