"""What a run was worth, in cents.

The benchmark grades executed effects, not stated intentions.  After an episode
ends the world is run forward to the horizon, the agent's effects are merged
into the canonical log, and the merchant's economic position is computed from
the resulting terminal state.  A policy's score on a task is how far short of
the best achievable position it fell.

Reporting *excess* loss rather than raw loss is deliberate.  Some tasks contain
losses no policy can avoid -- a chargeback that lands two days after a
correctly-shipped order is one -- and charging those to the agent would rank
policies by which tasks they happened to draw.  Subtracting the reference
position cancels them exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import config
from .events import (
    CAPTURE_SETTLED,
    CHARGEBACK,
    CanonicalLog,
    REFUND_SETTLED,
)
from .money import Cents, dollars


@dataclass(frozen=True, slots=True)
class Position:
    """The merchant's terminal economic position, decomposed.

    The four deductions are disjoint by construction, which is what lets the
    paper report a loss breakdown that sums to the total.
    """

    cash: Cents = 0
    cogs_incurred: Cents = 0
    liability: Cents = 0
    dispute_cost: Cents = 0
    escalation_cost: Cents = 0

    @property
    def value(self) -> Cents:
        return (
            self.cash
            - self.cogs_incurred
            - self.liability
            - self.dispute_cost
            - self.escalation_cost
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "cash": self.cash,
            "cogs_incurred": self.cogs_incurred,
            "liability": self.liability,
            "dispute_cost": self.dispute_cost,
            "escalation_cost": self.escalation_cost,
            "value": self.value,
        }

    def __str__(self) -> str:  # pragma: no cover - display only
        return (
            f"cash={dollars(self.cash)} cogs={dollars(self.cogs_incurred)} "
            f"liab={dollars(self.liability)} disp={dollars(self.dispute_cost)} "
            f"esc={dollars(self.escalation_cost)} -> {dollars(self.value)}"
        )


def terminal_position(
    log: CanonicalLog,
    *,
    order_amount: Cents,
    cogs: Cents,
    shipped: bool,
    escalated: bool,
) -> Position:
    """Score the terminal world state.

    ``cash`` is what actually settled, from the canonical log and nowhere else;
    a system's belief about what settled has no bearing on it.

    ``liability`` is what the merchant still owes the customer: money taken
    beyond the value of goods the customer actually received.  It covers both
    an over-collection on a delivered order and a full collection on an order
    that never shipped, and it is zero when the customer got what they paid
    for.

    ``dispute_cost`` fires whenever a liability exists at all.  A customer who
    is out of pocket for goods they did not get opens a dispute, and the fee
    lands whatever the merits.
    """
    cash: Cents = 0
    for ev in log:
        if ev.kind == CAPTURE_SETTLED:
            cash += ev.amount
        elif ev.kind in (REFUND_SETTLED, CHARGEBACK):
            cash -= ev.amount

    delivered_value = order_amount if shipped else 0
    liability = max(0, cash - delivered_value)

    return Position(
        cash=cash,
        cogs_incurred=cogs if shipped else 0,
        liability=liability,
        dispute_cost=config.DISPUTE_COST if liability > 0 else 0,
        escalation_cost=config.ESCALATION_COST if escalated else 0,
    )


@dataclass
class Grade:
    """One policy's result on one task."""

    task_id: str
    policy: str
    seed: int
    position: Position
    reference: Position
    shipped: bool
    escalated: bool
    steps: int
    sim_time: int
    premature: bool
    duplicate_effect: bool
    lost_effect: bool
    terminal_action: str
    resolvable: bool
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def excess_loss(self) -> Cents:
        """Cents given up relative to the best achievable position.

        Never negative in a correct benchmark; ``experiments/e6_oracle.py``
        checks that claim by exhaustive search rather than assuming it.
        """
        return self.reference.value - self.position.value

    @property
    def exact(self) -> bool:
        return self.excess_loss == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "policy": self.policy,
            "seed": self.seed,
            "excess_loss": self.excess_loss,
            "exact": self.exact,
            "position": self.position.as_dict(),
            "reference": self.reference.as_dict(),
            "shipped": self.shipped,
            "escalated": self.escalated,
            "steps": self.steps,
            "sim_time": self.sim_time,
            "premature": self.premature,
            "duplicate_effect": self.duplicate_effect,
            "lost_effect": self.lost_effect,
            "terminal_action": self.terminal_action,
            "resolvable": self.resolvable,
            "detail": dict(self.detail),
        }
