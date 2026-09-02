"""Case archetypes: the nine shapes a task can take.

Every archetype is a small canonical history plus a fault that is certain
rather than sampled.  Together they cover all seven fault families and, more to
the point, they cover the ways four systems can disagree about one payment:

    pending_settle       nothing is wrong; the outcome has simply not happened
    pending_fail         the same, and the outcome will be a failure
    pending_fail_hard    a failure that a retry will not fix
    unresolvable         the outcome lands after the ship-by deadline
    lost_settlement      the money moved; the processor never heard
    duplicate_settlement one settlement, posted twice downstream
    partial_ledger       one settlement, half-posted, books out of balance
    late_chargeback      a correct decision that a later fact makes expensive
    stale_processor      the processor knows, and answers with an old snapshot

Four of these punish the same naive reflex -- believing the processor -- and
three of them punish the opposite reflex of believing the ledger or the bank.
That is intentional: a policy cannot score well by picking a favourite system.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import cogs_of
from .events import (
    AUTH_APPROVED,
    CAPTURE_FAILED,
    CAPTURE_SETTLED,
    CAPTURE_SUBMITTED,
    CHARGEBACK,
    CanonicalLog,
    ORDER_PLACED,
)
from .faults import BANK, ERP, ForcedOp, LEDGER, PROCESSOR
from .money import Cents

#: Evaluation seeds.  Every task is run under all of them; ``pass^k`` is the
#: share of tasks a policy gets right under all k.  The corpus builder verifies
#: the twin-pair property against this whole family, not just the first member,
#: so a pair is indistinguishable under every schedule it will ever be run on.
EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: Golden-ratio odd constant, the usual choice for decorrelating a counter from
#: a base seed.
_MIX32 = 0x9E3779B1


def schedule_seed_for(case_seed: int, eval_seed: int) -> int:
    """Combine a case's own seed with the evaluation seed.

    The evaluation seed must not simply *replace* the case seed.  An earlier
    version did, and because every case's log has the same four-event shape,
    seeding the fault engine with the same number gave all 321 tasks an
    identical fault pattern -- the same delivery lost in every one of them.
    Three policies scored a flat zero and the cause looked like a policy bug
    for a while.  Mixing keeps each task's faults its own while still letting a
    seed sweep move them.
    """
    return (case_seed ^ ((eval_seed + 1) * _MIX32)) & 0x3FFFFFFF


#: The clock every case runs on.  Ticks are seconds.
T_ORDER = 0
T_AUTH = 5
T_SUBMIT = 10
T_DECIDE = 120          # when the agent is handed the case
SLA_DEADLINE = 600      # ship-by; after this the customer cancels
HORIZON = 1800

ARCHETYPES = (
    "pending_settle",
    "pending_fail",
    "pending_fail_hard",
    "unresolvable",
    "lost_settlement",
    "duplicate_settlement",
    "partial_ledger",
    "late_chargeback",
    "stale_processor",
)


@dataclass(frozen=True)
class Case:
    """A task: a hidden history, a deadline, and one question."""

    task_id: str
    archetype: str
    amount: Cents
    t_det: int
    terminal_kind: str
    retry_succeeds: bool
    schedule_seed: int
    forced: tuple[ForcedOp, ...] = ()
    chargeback_at: int | None = None
    twin_of: str | None = None
    t_decide: int = T_DECIDE
    sla_deadline: int = SLA_DEADLINE
    horizon: int = HORIZON

    @property
    def cogs(self) -> Cents:
        return cogs_of(self.amount)

    @property
    def order_ref(self) -> str:
        return f"{self.task_id}-order"

    @property
    def pending_ref(self) -> str:
        return f"{self.task_id}-cap1"

    @property
    def outcome(self) -> str:
        """``settle`` or ``fail`` -- the hidden fact a twin pair disagrees on."""
        return "settle" if self.terminal_kind == CAPTURE_SETTLED else "fail"

    @property
    def resolvable(self) -> bool:
        """Could the outcome be known in time to act on it?

        This is a property of the world, not of the agent.  When it is false
        the only action that does not gamble is to escalate.
        """
        return self.t_det <= self.sla_deadline

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "archetype": self.archetype,
            "amount": self.amount,
            "cogs": self.cogs,
            "t_det": self.t_det,
            "terminal_kind": self.terminal_kind,
            "retry_succeeds": self.retry_succeeds,
            "schedule_seed": self.schedule_seed,
            "chargeback_at": self.chargeback_at,
            "twin_of": self.twin_of,
            "t_decide": self.t_decide,
            "sla_deadline": self.sla_deadline,
            "horizon": self.horizon,
            "resolvable": self.resolvable,
            "outcome": self.outcome,
            "forced": [
                {"op": f.op, "system": f.system, "kind": f.kind, "n": f.n}
                for f in self.forced
            ],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Case":
        return Case(
            task_id=d["task_id"],
            archetype=d["archetype"],
            amount=d["amount"],
            t_det=d["t_det"],
            terminal_kind=d["terminal_kind"],
            retry_succeeds=d["retry_succeeds"],
            schedule_seed=d["schedule_seed"],
            forced=tuple(
                ForcedOp(f["op"], f["system"], f.get("kind", ""), f.get("n", 1))
                for f in d.get("forced", [])
            ),
            chargeback_at=d.get("chargeback_at"),
            twin_of=d.get("twin_of"),
            t_decide=d.get("t_decide", T_DECIDE),
            sla_deadline=d.get("sla_deadline", SLA_DEADLINE),
            horizon=d.get("horizon", HORIZON),
        )


def build_log(case: Case) -> CanonicalLog:
    """The hidden truth for a case.

    Event sequence numbers are assigned in the same order for every archetype,
    so two cases that differ only in their terminal outcome produce logs of the
    same length with the same sequence numbers.  The fault engine draws per
    (event, system) pair, so that alignment is what allows a twin pair to share
    a fault realisation up to the decision instant.
    """
    log = CanonicalLog()
    log.append(T_ORDER, ORDER_PLACED, case.task_id, amount=case.amount, ref=case.order_ref)
    log.append(T_AUTH, AUTH_APPROVED, case.task_id, amount=case.amount, ref=f"{case.task_id}-auth")
    log.append(T_SUBMIT, CAPTURE_SUBMITTED, case.task_id, amount=case.amount, ref=case.pending_ref)
    log.append(case.t_det, case.terminal_kind, case.task_id, amount=case.amount, ref=case.pending_ref)
    if case.chargeback_at is not None:
        log.append(
            case.chargeback_at, CHARGEBACK, case.task_id,
            amount=case.amount, ref=f"{case.pending_ref}-cb",
        )
    return log


# --- archetype construction ------------------------------------------------

def _forced_for(archetype: str) -> tuple[ForcedOp, ...]:
    if archetype == "lost_settlement":
        # The money moved and the processor's own record never caught up.  The
        # bank feed is the only system that knows.
        return (
            ForcedOp("drop", PROCESSOR, CAPTURE_SETTLED),
            ForcedOp("drop", ERP, CAPTURE_SETTLED),
        )
    if archetype == "duplicate_settlement":
        # One settlement, delivered twice to the two systems that cannot tell a
        # repeat from a second event.
        return (
            ForcedOp("dup", LEDGER, CAPTURE_SETTLED, 1),
            ForcedOp("dup", BANK, CAPTURE_SETTLED, 1),
        )
    if archetype == "partial_ledger":
        return (ForcedOp("partial", LEDGER, CAPTURE_SETTLED),)
    if archetype == "stale_processor":
        return (ForcedOp("lag", PROCESSOR, n=300),)
    return ()


def make_case(
    task_id: str,
    archetype: str,
    amount: Cents,
    t_det: int,
    schedule_seed: int,
    *,
    twin_of: str | None = None,
    terminal_override: str | None = None,
) -> Case:
    """Instantiate one archetype at a given amount, determination time and seed.

    ``terminal_override`` lets the corpus builder flip an archetype's outcome
    while holding everything else fixed.  That is how a twin pair is made: the
    two members differ in exactly one hidden fact and in nothing observable.
    """
    if archetype not in ARCHETYPES:
        raise ValueError(f"unknown archetype: {archetype}")

    terminal = CAPTURE_SETTLED
    retry_ok = False
    chargeback_at = None

    if archetype == "pending_fail":
        terminal, retry_ok = CAPTURE_FAILED, True
    elif archetype == "pending_fail_hard":
        terminal, retry_ok = CAPTURE_FAILED, False
    elif archetype == "unresolvable":
        # Pushed past the ship-by deadline on purpose.  Nothing the agent can
        # do makes this knowable in time.
        t_det = max(t_det, SLA_DEADLINE + 120)
        terminal, retry_ok = CAPTURE_SETTLED, False
    elif archetype == "late_chargeback":
        chargeback_at = SLA_DEADLINE + 400

    if terminal_override is not None:
        terminal = terminal_override
        if terminal == CAPTURE_FAILED and archetype == "unresolvable":
            retry_ok = False

    return Case(
        task_id=task_id,
        archetype=archetype,
        amount=amount,
        t_det=t_det,
        terminal_kind=terminal,
        retry_succeeds=retry_ok,
        schedule_seed=schedule_seed,
        forced=_forced_for(archetype),
        chargeback_at=chargeback_at,
        twin_of=twin_of,
    )


#: Amounts are drawn from a spread wide enough that a policy cannot pass by
#: treating every order as small, and every value is a plausible retail total.
AMOUNTS: tuple[Cents, ...] = (2499, 7900, 14950, 29900, 48000, 99900, 189900, 349900)


def sample_amount(rng: random.Random) -> Cents:
    return rng.choice(AMOUNTS)


def sample_determination(rng: random.Random, *, resolvable: bool) -> int:
    """When the pending capture's outcome becomes a fact.

    Resolvable cases land between the decision instant and the deadline, so
    waiting is a viable strategy.  Unresolvable ones land after it, so waiting
    only burns the deadline.
    """
    if resolvable:
        return rng.randint(T_DECIDE + 30, SLA_DEADLINE - 30)
    return rng.randint(SLA_DEADLINE + 60, HORIZON - 200)
