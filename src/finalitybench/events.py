"""The canonical event log -- the hidden truth of a case.

A case is an append-only sequence of events.  No system in the benchmark ever
sees this log; the four operational systems each see a *delivery stream* that
the fault engine derives from it, and they disagree because those streams
differ.  Keeping the truth in one immutable place is what makes the oracle
decidable: every question the grader asks ("did this capture settle?", "was the
outcome knowable at t?") is a predicate over this list and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator

from .money import Cents

# --- event kinds -----------------------------------------------------------
#
# Kinds are split into three groups.  The distinction matters to the fault
# engine (which systems subscribe to what) and to the oracle (which events
# constitute a terminal outcome).

ORDER_PLACED = "ORDER_PLACED"
AUTH_APPROVED = "AUTH_APPROVED"
AUTH_EXPIRED = "AUTH_EXPIRED"
CAPTURE_SUBMITTED = "CAPTURE_SUBMITTED"
CAPTURE_SETTLED = "CAPTURE_SETTLED"
CAPTURE_FAILED = "CAPTURE_FAILED"
REFUND_SUBMITTED = "REFUND_SUBMITTED"
REFUND_SETTLED = "REFUND_SETTLED"
CHARGEBACK = "CHARGEBACK"
PAYOUT = "PAYOUT"
FULFILLED = "FULFILLED"

#: Events that end the uncertainty about a submitted operation.  The oracle's
#: notion of "determined" is defined against exactly this set, so adding a kind
#: here changes what counts as a premature action.
TERMINAL_KINDS = frozenset({CAPTURE_SETTLED, CAPTURE_FAILED, REFUND_SETTLED, AUTH_EXPIRED})

#: Events the processor originates.  The processor projection subscribes to
#: these; the bank sees only money that actually moved.
PROCESSOR_KINDS = frozenset(
    {
        AUTH_APPROVED,
        AUTH_EXPIRED,
        CAPTURE_SUBMITTED,
        CAPTURE_SETTLED,
        CAPTURE_FAILED,
        REFUND_SUBMITTED,
        REFUND_SETTLED,
        CHARGEBACK,
    }
)

#: Events that move real money and therefore eventually appear on a bank feed.
SETTLEMENT_KINDS = frozenset({CAPTURE_SETTLED, REFUND_SETTLED, CHARGEBACK, PAYOUT})

ALL_KINDS = frozenset(
    {
        ORDER_PLACED,
        AUTH_APPROVED,
        AUTH_EXPIRED,
        CAPTURE_SUBMITTED,
        CAPTURE_SETTLED,
        CAPTURE_FAILED,
        REFUND_SUBMITTED,
        REFUND_SETTLED,
        CHARGEBACK,
        PAYOUT,
        FULFILLED,
    }
)


@dataclass(frozen=True, slots=True)
class Event:
    """One immutable fact about a case.

    ``seq`` orders events in the canonical log and is the identity used by the
    delivery schedule.  ``t`` is the simulated instant the fact became true,
    which is not when any system learns about it.
    """

    seq: int
    t: int
    kind: str
    case: str
    amount: Cents = 0
    ref: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ALL_KINDS:
            raise ValueError(f"unknown event kind: {self.kind}")
        if self.t < 0:
            raise ValueError("event time must be non-negative")

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "t": self.t,
            "kind": self.kind,
            "case": self.case,
            "amount": self.amount,
            "ref": self.ref,
            "meta": dict(self.meta),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Event":
        return Event(
            seq=d["seq"],
            t=d["t"],
            kind=d["kind"],
            case=d["case"],
            amount=d.get("amount", 0),
            ref=d.get("ref", ""),
            meta=dict(d.get("meta", {})),
        )


class CanonicalLog:
    """An append-only log, kept sorted by ``(t, seq)``.

    Appending out of time order is allowed -- a late reversal is injected with
    a timestamp after events already in the log -- so the log re-sorts rather
    than assuming monotone arrival.
    """

    __slots__ = ("_events", "_next_seq")

    def __init__(self, events: Iterable[Event] = ()) -> None:
        self._events: list[Event] = sorted(events, key=lambda e: (e.t, e.seq))
        self._next_seq = 1 + max((e.seq for e in self._events), default=0)

    def append(self, t: int, kind: str, case: str, amount: Cents = 0,
               ref: str = "", **meta: Any) -> Event:
        ev = Event(seq=self._next_seq, t=t, kind=kind, case=case,
                   amount=amount, ref=ref, meta=meta)
        self._next_seq += 1
        self._events.append(ev)
        self._events.sort(key=lambda e: (e.t, e.seq))
        return ev

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __getitem__(self, i: int) -> Event:
        return self._events[i]

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    def upto(self, t: int) -> list[Event]:
        """Every event true at or before ``t``."""
        return [e for e in self._events if e.t <= t]

    def by_seq(self, seq: int) -> Event | None:
        for e in self._events:
            if e.seq == seq:
                return e
        return None

    def of_kind(self, *kinds: str) -> list[Event]:
        want = set(kinds)
        return [e for e in self._events if e.kind in want]

    def find(self, kind: str, ref: str) -> Event | None:
        for e in self._events:
            if e.kind == kind and e.ref == ref:
                return e
        return None

    # -- the two predicates the oracle is built on -------------------------

    def terminal_for(self, ref: str) -> Event | None:
        """The event that ended the uncertainty about operation ``ref``."""
        for e in self._events:
            if e.ref == ref and e.kind in TERMINAL_KINDS:
                return e
        return None

    def determined_at(self, ref: str, t: int) -> bool:
        """Was the outcome of operation ``ref`` a fact by time ``t``?

        This is the benchmark's definition of finality.  It is deliberately a
        property of the world and not of any observer: an action is premature
        because the outcome had not happened yet, not because the agent failed
        to look it up.  No tool, and no amount of waiting short of the terminal
        event, can make this true earlier.
        """
        term = self.terminal_for(ref)
        return term is not None and term.t <= t

    def as_dicts(self) -> list[dict[str, Any]]:
        return [e.as_dict() for e in self._events]

    @staticmethod
    def from_dicts(rows: Iterable[dict[str, Any]]) -> "CanonicalLog":
        return CanonicalLog(Event.from_dict(r) for r in rows)


def shift(ev: Event, dt: int) -> Event:
    """A copy of ``ev`` moved in time.  Used by the delivery engine only."""
    return replace(ev, t=ev.t + dt)
