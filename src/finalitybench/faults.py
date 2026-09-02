"""The fault engine: how a canonical event reaches (or fails to reach) a system.

Each of the four operational systems is fed a *delivery stream* derived from
the canonical log.  With no faults enabled the streams differ only by a fixed
per-system latency, and the four systems agree as soon as that latency passes.
Turning on a fault family perturbs one specific property of the streams, which
is what lets an ablation attribute loss to a cause.

Two of the seven families are not delivery faults and are handled elsewhere,
because pretending otherwise would misplace them in the ablation:

``STALE_READ``      is a property of a *read*, not of a delivery.  The schedule
                    records a per-system read lag; :mod:`projections` applies
                    it when the agent looks.
``LATE_REVERSAL``   is a property of the *world*.  A chargeback that lands after
                    the agent has shipped is a new canonical fact, not a
                    mis-delivered old one, so it is injected into the log by
                    :mod:`world`.

Everything is drawn from ``random.Random(seed)`` and nothing consults wall
time, so a schedule is a pure function of ``(seed, families, intensity)``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Iterable

from .events import (
    CAPTURE_SUBMITTED,
    CanonicalLog,
    Event,
    ORDER_PLACED,
    FULFILLED,
    PROCESSOR_KINDS,
    SETTLEMENT_KINDS,
    CAPTURE_SETTLED,
    REFUND_SETTLED,
)

# --- systems ---------------------------------------------------------------

PROCESSOR = "processor"
LEDGER = "ledger"
ERP = "erp"
BANK = "bank"

SYSTEMS = (PROCESSOR, LEDGER, ERP, BANK)

#: What each system is told about.  A system that never subscribes to an event
#: kind cannot be blamed for disagreeing about it.
SUBSCRIPTIONS: dict[str, frozenset[str]] = {
    PROCESSOR: PROCESSOR_KINDS,
    LEDGER: frozenset(SETTLEMENT_KINDS | {CAPTURE_SUBMITTED}),
    ERP: frozenset({ORDER_PLACED, FULFILLED, CAPTURE_SETTLED, REFUND_SETTLED}),
    BANK: SETTLEMENT_KINDS,
}

#: Baseline propagation latency in ticks, before any fault is applied.  The
#: bank is not listed because it settles in batches; see ``BANK_BATCH``.
BASE_LATENCY: dict[str, int] = {PROCESSOR: 1, LEDGER: 2, ERP: 3}

#: The bank feed posts on a fixed cycle.  A settlement becomes visible at the
#: first batch boundary at least ``BANK_LAG`` ticks after the money moved.
BANK_BATCH = 60
BANK_LAG = 15

# --- fault families --------------------------------------------------------

DELAY = "delay"
DUPLICATE = "duplicate"
LOSS = "loss"
REORDER = "reorder"
PARTIAL_COMMIT = "partial_commit"
STALE_READ = "stale_read"
LATE_REVERSAL = "late_reversal"

#: All seven fault families the benchmark models.
FAULT_FAMILIES = (DELAY, DUPLICATE, LOSS, REORDER, PARTIAL_COMMIT, STALE_READ, LATE_REVERSAL)

#: The six a :class:`FaultProfile` controls.  These are the ablation arms.
#:
#: ``LATE_REVERSAL`` is deliberately absent.  It is not a property of how a
#: message was delivered but of what happened in the world -- a chargeback is a
#: new fact, not a mis-delivered old one -- so it cannot be switched on for an
#: existing canonical log without changing the task itself.  It is realised by
#: the ``late_chargeback`` archetype and ablated by removing that archetype
#: from the corpus, which ``experiments/e2_ablation.py`` does separately.  An
#: earlier version listed it here; it fired exactly zero times in 1,605
#: episodes, which is what a family that nothing implements looks like.
PROFILE_FAMILIES = (DELAY, DUPLICATE, LOSS, REORDER, PARTIAL_COMMIT, STALE_READ)

#: Families that perturb the delivery streams and are therefore realised here.
DELIVERY_FAMILIES = frozenset({DELAY, DUPLICATE, LOSS, REORDER, PARTIAL_COMMIT})


@dataclass(frozen=True, slots=True)
class Delivery:
    """One appearance of one canonical event inside one system."""

    event_seq: int
    system: str
    at_t: int
    copy: int = 0
    mutation: str = ""

    @property
    def is_duplicate(self) -> bool:
        return self.copy > 0


@dataclass
class FaultProfile:
    """Which families are on, and how hard.

    ``intensity`` is the per-eligible-delivery probability that a family fires.
    One number keeps the ablation honest: every arm of the fault-family study
    uses the same intensity, so an arm's effect is not confounded with a
    different tuning.
    """

    families: frozenset[str] = frozenset(PROFILE_FAMILIES)
    intensity: float = 0.30
    max_delay: int = 240
    max_duplicates: int = 2
    max_read_lag: int = 90
    #: Reordering only exchanges deliveries that are already close together.
    #: An unbounded swap would let a message arrive hundreds of ticks before it
    #: was sent, which no queue does -- and which would have quietly destroyed
    #: the paired-counterfactual construction by revealing a terminal outcome
    #: before the decision instant.  Sixty ticks is a delivery window.
    max_reorder_gap: int = 60

    def enabled(self, family: str) -> bool:
        return family in self.families

    @staticmethod
    def none() -> "FaultProfile":
        return FaultProfile(families=frozenset(), intensity=0.0)

    @staticmethod
    def only(*families: str) -> "FaultProfile":
        return FaultProfile(families=frozenset(families))

    @staticmethod
    def all_but(*families: str) -> "FaultProfile":
        return FaultProfile(families=frozenset(PROFILE_FAMILIES) - set(families))

    def label(self) -> str:
        if not self.families:
            return "none"
        if set(self.families) == set(PROFILE_FAMILIES):
            return "all"
        return "+".join(sorted(self.families))


@dataclass
class Schedule:
    """A realised delivery plan plus the per-system read lags."""

    deliveries: list[Delivery] = field(default_factory=list)
    read_lag: dict[str, int] = field(default_factory=dict)
    profile: FaultProfile = field(default_factory=FaultProfile)
    fired: dict[str, int] = field(default_factory=dict)

    def for_system(self, system: str) -> list[Delivery]:
        return [d for d in self.deliveries if d.system == system]

    def count(self, family: str) -> int:
        return self.fired.get(family, 0)


def _bank_visible_at(t: int) -> int:
    """First batch boundary at least ``BANK_LAG`` after ``t``."""
    earliest = t + BANK_LAG
    return ((earliest + BANK_BATCH - 1) // BANK_BATCH) * BANK_BATCH


def base_delivery_time(ev: Event, system: str) -> int:
    if system == BANK:
        return _bank_visible_at(ev.t)
    return ev.t + BASE_LATENCY[system]


def build_schedule(log: CanonicalLog, profile: FaultProfile, seed: int) -> Schedule:
    """Derive the four delivery streams from the canonical log.

    The order of random draws is fixed by iterating events in canonical order
    and systems in ``SYSTEMS`` order, so adding a fault family to the profile
    does not reshuffle the draws of the families already enabled.  Without that
    property an ablation would compare two different worlds rather than the
    same world with one cause removed.
    """
    rng = random.Random(seed)
    deliveries: list[Delivery] = []
    fired: dict[str, int] = {f: 0 for f in FAULT_FAMILIES}

    for ev in log:
        for system in SYSTEMS:
            # The draws happen before the subscription test, not after, so the
            # random stream depends only on how many events and systems exist.
            # Paired counterfactual tasks differ in the *kind* of their terminal
            # event, and a kind change moves which systems subscribe; drawing
            # first keeps the two members of a pair on an identical stream up to
            # the point where they genuinely diverge.  It also keeps a fault
            # family's draws stable when another family is toggled for an
            # ablation.
            draw_loss = rng.random()
            draw_delay = rng.random()
            delay_amount = rng.randint(1, profile.max_delay)
            draw_dup = rng.random()
            dup_count = rng.randint(1, profile.max_duplicates)
            # Drawn here, not inside the emission loop below.  The loop only
            # runs for subscribed events, and a settlement is subscribed by
            # four systems where a failure is subscribed by one -- so drawing
            # inside it desynchronises the two members of a twin pair and then
            # gives them different stale-read lags.
            dup_offsets = [rng.randint(0, 30) for _ in range(profile.max_duplicates)]
            draw_partial = rng.random()

            if ev.kind not in SUBSCRIPTIONS[system]:
                continue

            if profile.enabled(LOSS) and draw_loss < profile.intensity:
                # A lost delivery is the one fault with no observable trace in
                # the system that lost it.  The disagreement is only visible by
                # comparing systems, which is the point.
                fired[LOSS] += 1
                continue

            at = base_delivery_time(ev, system)
            if profile.enabled(DELAY) and draw_delay < profile.intensity:
                at += delay_amount
                fired[DELAY] += 1

            mutation = ""
            if (
                profile.enabled(PARTIAL_COMMIT)
                and system == LEDGER
                and ev.kind in SETTLEMENT_KINDS
                and draw_partial < profile.intensity
            ):
                # Only the ledger has two legs to post, so only the ledger can
                # commit half of one.
                mutation = PARTIAL_COMMIT
                fired[PARTIAL_COMMIT] += 1

            deliveries.append(Delivery(ev.seq, system, at, 0, mutation))

            if profile.enabled(DUPLICATE) and draw_dup < profile.intensity:
                fired[DUPLICATE] += 1
                for k in range(1, dup_count + 1):
                    deliveries.append(
                        Delivery(ev.seq, system, at + dup_offsets[k - 1], k, mutation)
                    )

    if profile.enabled(REORDER):
        earliest = {e.seq: e.t for e in log}
        deliveries, swaps = _apply_reorder(deliveries, profile, seed, earliest)
        fired[REORDER] = swaps

    read_lag = {s: 0 for s in SYSTEMS}
    if profile.enabled(STALE_READ):
        for s in SYSTEMS:
            if rng.random() < profile.intensity:
                read_lag[s] = rng.randint(1, profile.max_read_lag)
                fired[STALE_READ] += 1

    deliveries.sort(key=lambda d: (d.at_t, d.system, d.event_seq, d.copy))
    return Schedule(deliveries, read_lag, profile, fired)


def _reorder_draw(seed: int, system: str, a: Delivery, b: Delivery) -> float:
    """A draw keyed on the identity of the two deliveries, not on their position.

    Reordering cannot take its numbers from the shared sequential generator.
    The two members of a paired counterfactual carry a different number of
    deliveries -- a settlement is broadcast to all four systems, a failure only
    to the processor -- so a sequential draw desynchronises the two streams and
    then reorders their *early* deliveries differently.  That leaks the hidden
    outcome into the observation at the decision instant, which is exactly what
    the pairs are built not to do.  Hashing the delivery identities keeps each
    decision independent of how many other deliveries exist.
    """
    key = f"{seed}|{system}|{a.event_seq}.{a.copy}|{b.event_seq}.{b.copy}"
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _apply_reorder(
    deliveries: list[Delivery], profile: FaultProfile, seed: int,
    earliest: dict[int, int],
) -> tuple[list[Delivery], int]:
    """Swap the arrival times of adjacent deliveries within a system.

    Reordering is applied by exchanging timestamps rather than by shuffling the
    list, so a reordered stream stays a permutation of the same arrivals and
    the total number of deliveries is unchanged.  That keeps ``REORDER``
    separable from ``LOSS`` and ``DUPLICATE`` in the ablation.

    ``earliest`` maps each event to the instant it became true.  A swap that
    would move a delivery before that instant is skipped: causality is not one
    of the things this fault engine is allowed to break.
    """
    swaps = 0
    by_system: dict[str, list[int]] = {s: [] for s in SYSTEMS}
    for i, d in enumerate(deliveries):
        by_system[d.system].append(i)

    for system in SYSTEMS:
        idx = sorted(by_system[system], key=lambda i: deliveries[i].at_t)
        for a, b in zip(idx, idx[1:]):
            if _reorder_draw(seed, system, deliveries[a], deliveries[b]) < profile.intensity:
                ta, tb = deliveries[a].at_t, deliveries[b].at_t
                if ta == tb or abs(tb - ta) > profile.max_reorder_gap:
                    continue
                # A swap must not hand a system a message about something that
                # has not happened yet.  Reordering means two messages arrive
                # in the wrong order relative to each other, not that one
                # arrives before it was sent.
                if tb < earliest[deliveries[a].event_seq]:
                    continue
                if ta < earliest[deliveries[b].event_seq]:
                    continue
                deliveries[a] = Delivery(
                    deliveries[a].event_seq, system, tb, deliveries[a].copy,
                    deliveries[a].mutation,
                )
                deliveries[b] = Delivery(
                    deliveries[b].event_seq, system, ta, deliveries[b].copy,
                    deliveries[b].mutation,
                )
                swaps += 1
    return deliveries, swaps


# --- forced faults ---------------------------------------------------------
#
# An archetype such as "the processor never learned the capture settled" needs
# that fault to be present every time, not with probability ``intensity``.
# Forced operations are part of the *task definition*; the random families
# above are the *environment condition* layered on top.  Keeping them separate
# is what makes the fault-family ablation interpretable: an ablation arm varies
# the environment, never the scenario.


@dataclass(frozen=True, slots=True)
class ForcedOp:
    op: str          # drop | dup | partial | lag
    system: str
    kind: str = ""
    n: int = 1


def apply_forced(schedule: Schedule, log: CanonicalLog, ops: Iterable[ForcedOp]) -> Schedule:
    """Rewrite a schedule so an archetype's defining fault is certain."""
    by_seq = {e.seq: e for e in log}
    deliveries = list(schedule.deliveries)
    read_lag = dict(schedule.read_lag)

    for op in ops:
        if op.op == "lag":
            read_lag[op.system] = max(read_lag.get(op.system, 0), op.n)
            continue

        targets = [
            d for d in deliveries
            if d.system == op.system and by_seq[d.event_seq].kind == op.kind
        ]

        if op.op == "drop":
            drop = {(d.event_seq, d.system, d.copy) for d in targets}
            deliveries = [
                d for d in deliveries if (d.event_seq, d.system, d.copy) not in drop
            ]
        elif op.op == "dup":
            originals = [d for d in targets if d.copy == 0]
            highest = max((d.copy for d in targets), default=0)
            for d in originals:
                for k in range(1, op.n + 1):
                    deliveries.append(
                        Delivery(d.event_seq, d.system, d.at_t + 4 * k, highest + k, d.mutation)
                    )
        elif op.op == "partial":
            replaced = []
            for d in deliveries:
                if d in targets:
                    replaced.append(
                        Delivery(d.event_seq, d.system, d.at_t, d.copy, PARTIAL_COMMIT)
                    )
                else:
                    replaced.append(d)
            deliveries = replaced
        else:
            raise ValueError(f"unknown forced op: {op.op}")

    deliveries.sort(key=lambda d: (d.at_t, d.system, d.event_seq, d.copy))
    return Schedule(deliveries, read_lag, schedule.profile, dict(schedule.fired))
