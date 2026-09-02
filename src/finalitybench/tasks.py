"""Corpus construction: archetype mix, verified twin pairs, and two splits.

Two things here are load-bearing.

**The twin pairs.**  A pair is two tasks whose four system views are byte-for-
byte identical at the decision instant and whose correct actions differ.  A
policy cannot tell them apart by looking, so any policy that commits at t=0
scores well on one and badly on the other, and its *pair-mean* is what the
paper reports.  The construction is checked rather than assumed: both members
are materialised, their observations compared, and the schedule reseeded until
they match.  They do not always match on the first try, because ``REORDER`` can
pull a post-decision delivery forward across the boundary, and the yield is
recorded instead of being quietly hidden.

**The hidden split.**  It is regenerated from a different master seed by the
same generator, not held out from the same draw.  Tuning against the public
split therefore cannot transfer through memorised task identities, only
through whatever the generator makes true of every draw.  That is the property
``experiments/e4_contamination.py`` measures.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .events import CAPTURE_FAILED, CAPTURE_SETTLED
from .faults import FaultProfile
from .projections import SystemViews
from .world import (
    ARCHETYPES,
    Case,
    EVAL_SEEDS,
    SLA_DEADLINE,
    T_DECIDE,
    make_case,
    sample_amount,
    sample_determination,
)

#: Share of the corpus given to each archetype.  ``late_chargeback`` is rare on
#: purpose: a chargeback rate anywhere near the others would make refusing to
#: ship the winning strategy, which is not how card economics work.
MIX: dict[str, float] = {
    "pending_settle": 0.18,
    "pending_fail": 0.14,
    "pending_fail_hard": 0.08,
    "unresolvable": 0.12,
    "lost_settlement": 0.14,
    "duplicate_settlement": 0.12,
    "partial_ledger": 0.10,
    "late_chargeback": 0.04,
    "stale_processor": 0.08,
}

#: Archetypes whose members are generated as observationally identical pairs.
PAIRED = ("pending_settle", "unresolvable")

MAX_RESEED = 64


@dataclass
class Corpus:
    split: str
    master_seed: int
    cases: list[Case] = field(default_factory=list)
    pair_attempts: list[int] = field(default_factory=list)
    unpaired: int = 0

    @property
    def twin_pairs(self) -> list[tuple[Case, Case]]:
        by_id = {c.task_id: c for c in self.cases}
        out = []
        for c in self.cases:
            if c.twin_of and c.twin_of in by_id and c.task_id > c.twin_of:
                out.append((by_id[c.twin_of], c))
        return out

    def fingerprint(self) -> str:
        """A hash of the corpus definition, printed with every result table."""
        blob = json.dumps([c.as_dict() for c in self.cases], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for c in self.cases:
            counts[c.archetype] = counts.get(c.archetype, 0) + 1
        outcomes: dict[str, int] = {}
        for c in self.cases:
            outcomes[c.outcome] = outcomes.get(c.outcome, 0) + 1
        attempts = self.pair_attempts or [0]
        return {
            "split": self.split,
            "master_seed": self.master_seed,
            "n_tasks": len(self.cases),
            "n_pairs": len(self.twin_pairs),
            "unpaired_discarded": self.unpaired,
            "archetype_counts": dict(sorted(counts.items())),
            "outcome_counts": dict(sorted(outcomes.items())),
            "resolvable": sum(1 for c in self.cases if c.resolvable),
            "pair_reseed_mean": sum(attempts) / len(attempts),
            "pair_reseed_max": max(attempts),
            "fingerprint": self.fingerprint(),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "stats": self.stats(),
            "cases": [c.as_dict() for c in self.cases],
        }, indent=1))

    @staticmethod
    def load(path: Path) -> "Corpus":
        d = json.loads(Path(path).read_text())
        c = Corpus(d["stats"]["split"], d["stats"]["master_seed"])
        c.cases = [Case.from_dict(x) for x in d["cases"]]
        return c


def observations_match(
    a: Case, b: Case, profile: FaultProfile, seeds: Iterable[int] = EVAL_SEEDS
) -> bool:
    """Are the two cases indistinguishable to *every* tool at the decision instant?

    All four system views are compared, so a difference anywhere -- a bank
    line, a ledger balance, a timestamp -- disqualifies the pair.  The
    authoritative probe is checked as well, and must answer ``unknown`` on both
    members: a pair that the processor can resolve on the spot is not
    ambiguous, it is merely inconvenient, and including it would let a policy
    win the pair by paying five ticks.
    """
    from .env import Environment  # local import: env does not import tasks

    def canonical(view: dict[str, Any], task_id: str) -> str:
        """Blank out the case's own identifiers before comparing.

        Two tasks necessarily carry different ids, and those ids appear inside
        the views as operation references.  Comparing raw views therefore
        always reports a difference and says nothing.  What the pairs actually
        need is indistinguishability *up to the renaming of the case*: an agent
        is handed one case, is told its references, and must not be able to
        tell which member of the pair it is looking at from anything else.
        """
        return json.dumps(view, sort_keys=True).replace(task_id, "CASE")

    for seed in seeds:
        ea = Environment(a, profile=profile, seed=seed)
        eb = Environment(b, profile=profile, seed=seed)
        if canonical(ea.views.read_all(a.t_decide), a.task_id) != canonical(
            eb.views.read_all(b.t_decide), b.task_id
        ):
            return False
        if ea.probe_status(a.pending_ref) != "unknown":
            return False
        if eb.probe_status(b.pending_ref) != "unknown":
            return False
    return True


def _make_pair(
    idx: int, family: str, rng: random.Random, profile: FaultProfile, split: str
) -> tuple[list[Case], int]:
    """Build one twin pair, reseeding the fault schedule until it is valid.

    The two members carry different archetype labels where the outcome changes
    what the case *is*: a resolvable capture that will fail unrecoverably is a
    ``pending_fail_hard``, not a ``pending_settle`` wearing a different hat.
    An unresolvable case keeps its label either way, because what makes it
    unresolvable is the timing rather than the outcome.
    """
    resolvable = family != "unresolvable"
    amount = sample_amount(rng)
    t_det = sample_determination(rng, resolvable=resolvable)
    base = f"{split}-{idx:04d}"
    arch_a = "pending_settle" if resolvable else "unresolvable"
    arch_b = "pending_fail_hard" if resolvable else "unresolvable"

    for attempt in range(1, MAX_RESEED + 1):
        seed = rng.randrange(1 << 30)
        a = make_case(f"{base}a", arch_a, amount, t_det, seed,
                      terminal_override=CAPTURE_SETTLED)
        b = make_case(f"{base}b", arch_b, amount, t_det, seed,
                      terminal_override=CAPTURE_FAILED, twin_of=f"{base}a")
        if observations_match(a, b, profile):
            return [a, b], attempt
    return [], MAX_RESEED


def build_corpus(
    *,
    n_tasks: int = 320,
    master_seed: int = 20260902,
    split: str = "public",
    profile: FaultProfile | None = None,
) -> Corpus:
    """Draw a corpus.  Deterministic in ``(n_tasks, master_seed, split)``."""
    profile = profile or FaultProfile()
    rng = random.Random(master_seed)
    corpus = Corpus(split=split, master_seed=master_seed)

    quota = {a: max(1, round(n_tasks * share)) for a, share in MIX.items()}
    idx = 0

    # Paired families first.  Each draw yields two tasks and consumes one unit
    # of quota from each of the two archetypes it produces.
    pair_budget = {
        "pending": min(quota["pending_settle"], quota["pending_fail_hard"]),
        "unresolvable": quota["unresolvable"] // 2,
    }
    produced: dict[str, int] = {a: 0 for a in ARCHETYPES}
    for family, n_pairs in pair_budget.items():
        for _ in range(n_pairs):
            idx += 1
            pair, attempts = _make_pair(idx, family, rng, profile, split)
            if not pair:
                corpus.unpaired += 1
                continue
            corpus.cases.extend(pair)
            corpus.pair_attempts.append(attempts)
            for c in pair:
                produced[c.archetype] += 1

    # The rest are single tasks; their difficulty is structural rather than a
    # matter of an outcome nobody can see yet.
    for archetype, want in quota.items():
        for _ in range(max(0, want - produced[archetype])):
            idx += 1
            amount = sample_amount(rng)
            t_det = sample_determination(rng, resolvable=True)
            corpus.cases.append(
                make_case(f"{split}-{idx:04d}", archetype, amount, t_det,
                          rng.randrange(1 << 30))
            )

    corpus.cases.sort(key=lambda c: c.task_id)
    return corpus


def build_splits(
    *, n_tasks: int = 320, public_seed: int = 20260902, hidden_seed: int = 71041983,
    profile: FaultProfile | None = None,
) -> dict[str, Corpus]:
    """The public split and an independently regenerated hidden one."""
    return {
        "public": build_corpus(n_tasks=n_tasks, master_seed=public_seed,
                               split="public", profile=profile),
        "hidden": build_corpus(n_tasks=n_tasks, master_seed=hidden_seed,
                               split="hidden", profile=profile),
    }
