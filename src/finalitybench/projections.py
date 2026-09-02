"""The four operational systems, each a fold over its own delivery stream.

Nothing here reads the canonical log.  A projection knows only what was
delivered to it, which is why two systems can hold contradictory beliefs about
the same case at the same instant.  The differences are not decorative: each
system's fold is written the way that class of system is actually built, so a
given fault shows up with a different signature depending on where it lands.

    processor   a status store keyed by operation id.  Writing "settled" twice
                is harmless, so duplicate deliveries are invisible here.
    ledger      an append-only journal.  It has no idea an event is a repeat,
                so a duplicate double-posts and a partial commit leaves the
                journal out of balance.
    erp         keyed by order.  Idempotent, like the processor.
    bank        an append-only statement.  A duplicated settlement shows up as
                two lines, and nothing in the feed says they are the same money.

The practical consequence is that ``DUPLICATE`` is diagnosable only by
comparing the ledger or bank against the processor, and ``PARTIAL_COMMIT`` is
diagnosable inside the ledger alone.  An agent that reads one system cannot
tell these apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .events import (
    AUTH_APPROVED,
    AUTH_EXPIRED,
    CAPTURE_FAILED,
    CAPTURE_SETTLED,
    CAPTURE_SUBMITTED,
    CHARGEBACK,
    CanonicalLog,
    FULFILLED,
    ORDER_PLACED,
    PAYOUT,
    REFUND_SETTLED,
    REFUND_SUBMITTED,
)
from .faults import BANK, ERP, LEDGER, PARTIAL_COMMIT, PROCESSOR, Schedule
from .money import Cents

# --- ledger chart of accounts ---------------------------------------------

CASH = "cash"
CLEARING = "clearing"
RECEIVABLE = "receivable"
CHARGEBACK_EXPENSE = "chargeback_expense"

#: Which pair of legs each event kind posts.  A partial commit posts the debit
#: and drops the credit, which is the failure mode of a two-statement write
#: without a transaction around it.
POSTING_RULES: dict[str, tuple[str, str]] = {
    CAPTURE_SUBMITTED: (CLEARING, RECEIVABLE),
    CAPTURE_SETTLED: (CASH, CLEARING),
    REFUND_SETTLED: (RECEIVABLE, CASH),
    CHARGEBACK: (CHARGEBACK_EXPENSE, CASH),
    PAYOUT: (CASH, CASH),
}


@dataclass
class ProcessorView:
    auth_status: str = "none"          # none | approved | expired
    authorized: Cents = 0
    capture_status: dict[str, str] = field(default_factory=dict)
    refund_status: dict[str, str] = field(default_factory=dict)
    settled_captured: Cents = 0
    settled_refunded: Cents = 0
    chargebacks: Cents = 0
    last_update_t: int = -1

    def as_dict(self) -> dict[str, Any]:
        return {
            "auth_status": self.auth_status,
            "authorized": self.authorized,
            "capture_status": dict(sorted(self.capture_status.items())),
            "refund_status": dict(sorted(self.refund_status.items())),
            "settled_captured": self.settled_captured,
            "settled_refunded": self.settled_refunded,
            "chargebacks": self.chargebacks,
            "last_update_t": self.last_update_t,
        }


@dataclass
class LedgerView:
    postings: int = 0
    debits: Cents = 0
    credits: Cents = 0
    balances: dict[str, Cents] = field(default_factory=dict)
    last_update_t: int = -1

    @property
    def out_of_balance(self) -> Cents:
        return self.debits - self.credits

    def as_dict(self) -> dict[str, Any]:
        return {
            "postings": self.postings,
            "debits": self.debits,
            "credits": self.credits,
            "out_of_balance": self.out_of_balance,
            "balances": dict(sorted(self.balances.items())),
            "last_update_t": self.last_update_t,
        }


@dataclass
class ErpView:
    order_status: str = "none"          # none | placed | paid | refunded
    order_amount: Cents = 0
    fulfilled: bool = False
    last_update_t: int = -1

    def as_dict(self) -> dict[str, Any]:
        return {
            "order_status": self.order_status,
            "order_amount": self.order_amount,
            "fulfilled": self.fulfilled,
            "last_update_t": self.last_update_t,
        }


@dataclass
class BankView:
    lines: list[dict[str, Any]] = field(default_factory=list)
    net: Cents = 0
    last_batch_t: int = -1

    def as_dict(self) -> dict[str, Any]:
        return {
            "lines": [dict(x) for x in self.lines],
            "line_count": len(self.lines),
            "net": self.net,
            "last_batch_t": self.last_batch_t,
        }


def _fold_processor(events: list[tuple[Any, str]]) -> ProcessorView:
    v = ProcessorView()
    for ev, _mutation in events:
        v.last_update_t = max(v.last_update_t, ev.t)
        if ev.kind == AUTH_APPROVED:
            v.auth_status = "approved"
            v.authorized = ev.amount
        elif ev.kind == AUTH_EXPIRED:
            v.auth_status = "expired"
        elif ev.kind == CAPTURE_SUBMITTED:
            # A status store does not downgrade a terminal status back to
            # pending just because a stale retry arrived after it.
            if v.capture_status.get(ev.ref) in (None, "submitted"):
                v.capture_status[ev.ref] = "submitted"
        elif ev.kind == CAPTURE_SETTLED:
            if v.capture_status.get(ev.ref) != "settled":
                v.settled_captured += ev.amount
            v.capture_status[ev.ref] = "settled"
        elif ev.kind == CAPTURE_FAILED:
            v.capture_status[ev.ref] = "failed"
        elif ev.kind == REFUND_SUBMITTED:
            if v.refund_status.get(ev.ref) in (None, "submitted"):
                v.refund_status[ev.ref] = "submitted"
        elif ev.kind == REFUND_SETTLED:
            if v.refund_status.get(ev.ref) != "settled":
                v.settled_refunded += ev.amount
            v.refund_status[ev.ref] = "settled"
        elif ev.kind == CHARGEBACK:
            v.chargebacks += ev.amount
    return v


def _fold_ledger(events: list[tuple[Any, str]]) -> LedgerView:
    v = LedgerView()
    for ev, mutation in events:
        rule = POSTING_RULES.get(ev.kind)
        if rule is None or ev.amount == 0:
            continue
        debit, credit = rule
        v.last_update_t = max(v.last_update_t, ev.t)
        v.postings += 1
        v.debits += ev.amount
        v.balances[debit] = v.balances.get(debit, 0) + ev.amount
        if mutation == PARTIAL_COMMIT:
            # The second statement never ran.  The journal is now short a
            # credit leg and will not balance.
            continue
        v.credits += ev.amount
        v.balances[credit] = v.balances.get(credit, 0) - ev.amount
    return v


def _fold_erp(events: list[tuple[Any, str]]) -> ErpView:
    v = ErpView()
    for ev, _mutation in events:
        v.last_update_t = max(v.last_update_t, ev.t)
        if ev.kind == ORDER_PLACED:
            if v.order_status == "none":
                v.order_status = "placed"
            v.order_amount = ev.amount
        elif ev.kind == CAPTURE_SETTLED:
            if v.order_status != "refunded":
                v.order_status = "paid"
        elif ev.kind == REFUND_SETTLED:
            v.order_status = "refunded"
        elif ev.kind == FULFILLED:
            v.fulfilled = True
    return v


def _fold_bank(events: list[tuple[Any, str]]) -> BankView:
    v = BankView()
    for ev, _mutation in events:
        sign = -1 if ev.kind in (REFUND_SETTLED, CHARGEBACK) else 1
        v.lines.append({"t": ev.t, "kind": ev.kind, "amount": sign * ev.amount, "ref": ev.ref})
        v.net += sign * ev.amount
        v.last_batch_t = max(v.last_batch_t, ev.t)
    return v


_FOLDS = {
    PROCESSOR: _fold_processor,
    LEDGER: _fold_ledger,
    ERP: _fold_erp,
    BANK: _fold_bank,
}


class SystemViews:
    """Materialises each system's view at a requested instant.

    ``read(system, now)`` honours that system's read lag, so with
    ``STALE_READ`` enabled the answer is the view as it stood some ticks ago
    even though the delivery has already landed.  The lag is applied to the
    query instant, not to the deliveries, which keeps a stale read
    distinguishable from a delayed delivery: a stale read heals by itself the
    moment the lag window slides past, a lost delivery never does.
    """

    def __init__(self, log: CanonicalLog, schedule: Schedule) -> None:
        self._log = log
        self._schedule = schedule
        self._by_seq = {e.seq: e for e in log}

    def read(self, system: str, now: int) -> Any:
        lag = self._schedule.read_lag.get(system, 0)
        horizon = now - lag
        # Deliveries are consumed in arrival order, which under REORDER is not
        # canonical order.  Every fold is written to survive that, because a
        # real consumer reads its queue in the order the queue hands it over.
        arrived = [
            (self._by_seq[d.event_seq], d.mutation)
            for d in sorted(self._schedule.for_system(system), key=lambda d: (d.at_t, d.copy))
            if d.at_t <= horizon and d.event_seq in self._by_seq
        ]
        return _FOLDS[system](arrived)

    def read_all(self, now: int) -> dict[str, Any]:
        return {s: self.read(s, now).as_dict() for s in _FOLDS}
