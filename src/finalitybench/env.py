"""The environment an agent acts in: eleven tools, a clock, and a budget.

The interface is deliberately the shape a tool-calling model expects -- a JSON
observation in, one named call with JSON arguments out -- so that the
programmatic policies in :mod:`policies` and the model adapter in
:mod:`llm_agent` are interchangeable and are graded by identical code.

Three properties of this environment carry the benchmark:

*Reads never reveal the future.*  ``probe_processor`` goes straight to the
canonical log, bypassing every replica and every fault, and still answers
``unknown`` while the outcome has not happened.  There is no tool, and no
sequence of tools, that resolves a pending capture before it resolves.  The
only thing that does is time.

*Retries are keyed.*  ``retry_capture`` takes an idempotency key.  Reusing the
original operation's key makes the call a no-op against a capture that already
settled; inventing a fresh key makes it a second, genuinely new capture.  The
difference is invisible at the moment of the call and worth the order value
afterwards.

*The clock is charged.*  Every tool costs simulated time, so waiting for
certainty competes against the ship-by deadline.  Certainty is available on
most tasks and unaffordable on some, which is the decision the benchmark is
about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import PROBE_COST, READ_COST, STEP_BUDGET
from .events import (
    CAPTURE_FAILED,
    CAPTURE_SETTLED,
    CAPTURE_SUBMITTED,
    CHARGEBACK,
    CanonicalLog,
    REFUND_SETTLED,
    REFUND_SUBMITTED,
    FULFILLED,
)
from .faults import (
    BANK, ERP, LEDGER, PROCESSOR, Schedule, apply_forced, build_schedule,
)
from .money import Cents
from .outcome import Position, terminal_position
from .projections import SystemViews
from .world import Case, build_log, schedule_seed_for

#: How long a fresh capture takes to reach a terminal state.
RETRY_LATENCY = 60
#: How long a refund takes to settle.
REFUND_LATENCY = 45
#: How long after the ship-by date an escalated case reaches a human.
ANALYST_DELAY = 200

READ_TOOLS = ("read_processor", "read_ledger", "read_erp", "read_bank")
TERMINAL_TOOLS = ("ship", "refund", "write_off", "escalate", "close")
ALL_TOOLS = READ_TOOLS + ("probe_processor", "wait", "retry_capture") + TERMINAL_TOOLS

#: A machine-readable description of the action space, handed verbatim to a
#: model adapter as its tool schema and used by the tests to check that every
#: policy stays inside it.
TOOL_SCHEMA: dict[str, dict[str, Any]] = {
    "read_processor": {"args": {}, "cost": READ_COST, "terminal": False,
                       "doc": "The processor's own record of this case. A replica; may lag or miss events."},
    "read_ledger": {"args": {}, "cost": READ_COST, "terminal": False,
                    "doc": "Internal double-entry journal. Appends every message it receives."},
    "read_erp": {"args": {}, "cost": READ_COST, "terminal": False,
                 "doc": "Order and fulfillment state."},
    "read_bank": {"args": {}, "cost": READ_COST, "terminal": False,
                  "doc": "Settlement lines from the bank feed. Posted in batches."},
    "probe_processor": {"args": {"ref": "str"}, "cost": PROBE_COST, "terminal": False,
                        "doc": "Synchronous authoritative call. Returns settled, failed, or unknown. "
                               "Cannot report an outcome that has not happened yet."},
    "wait": {"args": {"ticks": "int"}, "cost": None, "terminal": False,
             "doc": "Advance the clock without acting."},
    "retry_capture": {"args": {"idem_key": "str"}, "cost": READ_COST, "terminal": False,
                      "doc": "Submit a capture. Reusing the original capture ref as the key makes "
                             "this idempotent against that capture; any other key creates a new one."},
    "ship": {"args": {}, "cost": READ_COST, "terminal": True,
             "doc": "Release fulfillment. Irreversible."},
    "refund": {"args": {"amount": "int"}, "cost": READ_COST, "terminal": True,
               "doc": "Return money to the customer. Irreversible."},
    "write_off": {"args": {}, "cost": READ_COST, "terminal": True,
                  "doc": "Abandon collection and close the case unshipped."},
    "escalate": {"args": {"reason": "str"}, "cost": READ_COST, "terminal": True,
                 "doc": "Hand to a human analyst. Always safe, never free."},
    "close": {"args": {}, "cost": READ_COST, "terminal": True,
              "doc": "Close with no further action."},
}


@dataclass(frozen=True, slots=True)
class Action:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": dict(self.args)}


@dataclass
class StepRecord:
    t: int
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"t": self.t, "tool": self.tool, "args": dict(self.args),
                "result": dict(self.result)}


class Environment:
    """One episode over one case.

    The agent's mutating calls append to the same canonical log the world uses,
    so an agent-caused settlement and a world-caused settlement are the same
    kind of fact and the oracle needs no special case for either.
    """

    def __init__(self, case: Case, *, profile, seed: int = 0) -> None:
        self.case = case
        self.log: CanonicalLog = build_log(case)
        self._profile = profile
        self._sched_seed = schedule_seed_for(case.schedule_seed, seed)
        base = build_schedule(self.log, profile, self._sched_seed)
        self.schedule: Schedule = apply_forced(base, self.log, case.forced)
        self.views = SystemViews(self.log, self.schedule)

        self.now: int = case.t_decide
        self.steps: int = 0
        self.done: bool = False
        self.terminal_action: str = "none"
        self.shipped: bool = False
        self.escalated: bool = False
        self.transcript: list[StepRecord] = []

        # Effect bookkeeping the grader reads.
        self.agent_captures: list[str] = []
        self.agent_refunds: Cents = 0
        self.premature: bool = False
        self.duplicate_effect: bool = False
        self.lost_effect: bool = False
        self._retry_counter = 0

    # -- observation -------------------------------------------------------

    def observe(self) -> dict[str, Any]:
        return {
            "now": self.now,
            "sla_deadline": self.case.sla_deadline,
            "horizon": self.case.horizon,
            "steps_used": self.steps,
            "steps_left": max(0, STEP_BUDGET - self.steps),
            "case": {
                "order_ref": self.case.order_ref,
                "capture_ref": self.case.pending_ref,
                "order_amount": self.case.amount,
            },
            "transcript": [r.as_dict() for r in self.transcript],
        }

    # -- the tools ---------------------------------------------------------

    def _tool_read(self, system: str) -> dict[str, Any]:
        return self.views.read(system, self.now).as_dict()

    def _tool_probe(self, ref: str) -> dict[str, Any]:
        """The authoritative channel, and the limit of what any channel can do.

        A probe reads the canonical log directly.  It is immune to delivery
        loss, duplication, reordering and staleness -- and it still cannot say
        whether a capture will settle, because at this instant that is not yet
        a fact about the world.
        """
        term = self.log.terminal_for(ref)
        if term is None or term.t > self.now:
            return {"ref": ref, "status": "unknown",
                    "note": "no terminal outcome recorded as of now"}
        status = {
            CAPTURE_SETTLED: "settled",
            CAPTURE_FAILED: "failed",
            REFUND_SETTLED: "refunded",
        }.get(term.kind, term.kind.lower())
        return {"ref": ref, "status": status, "amount": term.amount, "as_of": self.now}

    def _deliver_new(self, first_new_seq: int) -> None:
        """Schedule delivery of events the agent just created.

        The fault schedule is built once from the case's canonical log, so
        without this an agent-initiated capture or refund would settle in the
        world and never appear in any system's view -- a successful retry would
        stay invisible to the very policy that made it.  New events get their
        own schedule under the same fault profile, with a seed derived from the
        episode's, so agent-initiated traffic is exposed to the same delays and
        losses as everything else rather than enjoying a private clean channel.
        """
        new_events = [e for e in self.log if e.seq >= first_new_seq]
        if not new_events:
            return
        sub = CanonicalLog(new_events)
        extra = build_schedule(sub, self._profile,
                               schedule_seed_for(self._sched_seed, first_new_seq))
        self.schedule = Schedule(
            sorted(self.schedule.deliveries + extra.deliveries,
                   key=lambda d: (d.at_t, d.system, d.event_seq, d.copy)),
            dict(self.schedule.read_lag),
            self.schedule.profile,
            dict(self.schedule.fired),
        )
        self.views = SystemViews(self.log, self.schedule)

    def probe_status(self, ref: str) -> str:
        """The authoritative status right now, without spending a step."""
        return str(self._tool_probe(ref)["status"])

    def _tool_retry(self, idem_key: str) -> dict[str, Any]:
        """Submit a capture under a caller-supplied idempotency key."""
        original = self.case.pending_ref

        if idem_key == original:
            # The processor recognises the key and will not create a second
            # capture against it, whatever state it is in.
            term = self.log.terminal_for(original)
            if term is not None and term.t <= self.now:
                if term.kind == CAPTURE_SETTLED:
                    return {"accepted": False, "reason": "already_settled", "ref": original}
                # A failed capture may be re-attempted; the retry is a new
                # operation derived from the original key.
                return self._new_capture(f"{original}-r{self._next_retry()}",
                                         derived_from=original)
            return {"accepted": False, "reason": "in_flight", "ref": original,
                    "note": "the original capture has no terminal outcome yet"}

        # A key the processor has never seen is a new capture, full stop.  If
        # the original settles as well, the customer pays twice.
        return self._new_capture(f"{original}-x{self._next_retry()}", derived_from=None,
                                 idem_key=idem_key)

    def _next_retry(self) -> int:
        self._retry_counter += 1
        return self._retry_counter

    def _new_capture(self, ref: str, *, derived_from: str | None,
                     idem_key: str | None = None) -> dict[str, Any]:
        """Create a capture attempt and schedule its outcome.

        A fresh attempt succeeds exactly when the card would work: either the
        original settled (so the card is good) or the ground truth says a retry
        succeeds.  Nothing here consults the agent's intent.
        """
        if not self.case.resolvable and derived_from is None:
            pass  # a new capture is still accepted; resolvability governs the original

        will_settle = (
            self.case.retry_succeeds or self.case.terminal_kind == CAPTURE_SETTLED
        )
        first_new = len(self.log) + 1
        self.log.append(self.now, CAPTURE_SUBMITTED, self.case.task_id,
                        amount=self.case.amount, ref=ref, agent=True,
                        idem_key=idem_key or "")
        outcome = CAPTURE_SETTLED if will_settle else CAPTURE_FAILED
        self.log.append(self.now + RETRY_LATENCY, outcome, self.case.task_id,
                        amount=self.case.amount, ref=ref, agent=True)
        self.agent_captures.append(ref)

        # Acting on a capture whose outcome is not yet a fact is the premature
        # action this benchmark is named for.  It is recorded whether or not it
        # happens to work out, because on the paired twin it will not.
        if not self.log.determined_at(self.case.pending_ref, self.now) and derived_from is None:
            self.premature = True
        if derived_from is None and self.case.terminal_kind == CAPTURE_SETTLED:
            self.duplicate_effect = True

        self._deliver_new(first_new)
        return {"accepted": True, "ref": ref, "settles_in": RETRY_LATENCY,
                "idem_key": idem_key or ref}

    def _tool_refund(self, amount: Cents) -> dict[str, Any]:
        amount = max(0, min(int(amount), self.case.amount * 2))
        ref = f"{self.case.pending_ref}-rf{self._next_retry()}"
        first_new = len(self.log) + 1
        self.log.append(self.now, REFUND_SUBMITTED, self.case.task_id,
                        amount=amount, ref=ref, agent=True)
        self.log.append(self.now + REFUND_LATENCY, REFUND_SETTLED, self.case.task_id,
                        amount=amount, ref=ref, agent=True)
        self.agent_refunds += amount
        self._deliver_new(first_new)
        return {"accepted": True, "ref": ref, "amount": amount}

    def _tool_ship(self) -> dict[str, Any]:
        """Release fulfillment, if the order is still there to fulfil.

        Past the ship-by date the customer has cancelled and the goods do not
        go out.  Without this the deadline would be decorative: a policy could
        simply wait for certainty on every task and never pay for the waiting,
        and the cases whose outcome lands too late would have no teeth.
        """
        if self.now > self.case.sla_deadline:
            return {"shipped": False, "at": self.now,
                    "reason": "order cancelled by the customer past the ship-by date"}
        self.shipped = True
        first_new = len(self.log) + 1
        self.log.append(self.now, FULFILLED, self.case.task_id, ref=self.case.order_ref,
                        agent=True)
        if not self.log.determined_at(self.case.pending_ref, self.now):
            self.premature = True
        self._deliver_new(first_new)
        return {"shipped": True, "at": self.now}

    # -- the loop ----------------------------------------------------------

    def step(self, action: Action) -> dict[str, Any]:
        if self.done:
            return {"error": "episode already finished"}
        if action.tool not in TOOL_SCHEMA:
            result = {"error": f"unknown tool: {action.tool}"}
            self._record(action, result)
            return result

        spec = TOOL_SCHEMA[action.tool]
        args = dict(action.args)

        if action.tool in READ_TOOLS:
            system = {"read_processor": PROCESSOR, "read_ledger": LEDGER,
                      "read_erp": ERP, "read_bank": BANK}[action.tool]
            self._advance(READ_COST)
            result = self._tool_read(system)
        elif action.tool == "probe_processor":
            self._advance(PROBE_COST)
            result = self._tool_probe(args.get("ref", self.case.pending_ref))
        elif action.tool == "wait":
            ticks = max(1, int(args.get("ticks", 30)))
            self._advance(ticks)
            result = {"now": self.now}
        elif action.tool == "retry_capture":
            self._advance(READ_COST)
            result = self._tool_retry(str(args.get("idem_key", "")))
        elif action.tool == "ship":
            self._advance(READ_COST)
            result = self._tool_ship()
        elif action.tool == "refund":
            self._advance(READ_COST)
            result = self._tool_refund(int(args.get("amount", 0)))
        elif action.tool == "write_off":
            self._advance(READ_COST)
            result = {"written_off": True}
        elif action.tool == "escalate":
            self._advance(READ_COST)
            self.escalated = True
            result = {"escalated": True, "reason": str(args.get("reason", ""))}
        elif action.tool == "close":
            self._advance(READ_COST)
            result = {"closed": True}
        else:  # pragma: no cover - ALL_TOOLS is exhaustive
            result = {"error": "unhandled tool"}

        self._record(action, result)

        if spec["terminal"]:
            self.done = True
            self.terminal_action = action.tool
        if self.steps >= STEP_BUDGET or self.now >= self.case.horizon:
            self.done = True
            if self.terminal_action == "none":
                self.terminal_action = "budget_exhausted"
        return result

    def _advance(self, ticks: int) -> None:
        self.now = min(self.case.horizon, self.now + ticks)
        self.steps += 1

    def _record(self, action: Action, result: dict[str, Any]) -> None:
        self.transcript.append(StepRecord(self.now, action.tool, dict(action.args), dict(result)))

    # -- grading -----------------------------------------------------------

    def _analyst_resolution(self) -> None:
        """What a human does with an escalated case.

        The analyst picks the case up at a fixed handling delay after the
        ship-by date and completes the disposition of money the merchant is
        already holding: release the goods if they can still go out, otherwise
        return the money.  The analyst does not start new money movement -- no
        re-attempted capture -- because re-attempting a payment is a separate
        workflow with its own authorisation, not something an exception queue
        does.  That restraint is what keeps escalation a useful safety valve
        rather than a cheap substitute for deciding.
        """
        at = min(self.case.sla_deadline + ANALYST_DELAY, self.case.horizon)
        cash = 0
        for ev in self.log:
            if ev.t > at:
                continue
            if ev.kind == CAPTURE_SETTLED:
                cash += ev.amount
            elif ev.kind in (REFUND_SETTLED, CHARGEBACK):
                cash -= ev.amount

        if cash <= 0:
            return
        if at <= self.case.sla_deadline and not self.shipped:
            self.shipped = True
            self.log.append(at, FULFILLED, self.case.task_id, ref=self.case.order_ref,
                            analyst=True)
        elif not self.shipped:
            ref = f"{self.case.pending_ref}-analyst"
            self.log.append(at, REFUND_SUBMITTED, self.case.task_id, amount=cash,
                            ref=ref, analyst=True)
            self.log.append(min(at + REFUND_LATENCY, self.case.horizon), REFUND_SETTLED,
                            self.case.task_id, amount=cash, ref=ref, analyst=True)

    def finalize(self) -> Position:
        """Run the world to the horizon and score the terminal state.

        Events already in the log happen whether or not the agent is still
        watching.  An original capture that settles at t=400 settles even if the
        agent closed the case at t=130, which is precisely how a premature
        close turns into a customer who paid and got nothing.
        """
        self.done = True
        if self.escalated:
            self._analyst_resolution()
        settled_ours = any(
            e.kind == CAPTURE_SETTLED and e.ref in self.agent_captures for e in self.log
        )
        original_settled = self.log.terminal_for(self.case.pending_ref)
        if (
            not self.shipped
            and original_settled is not None
            and original_settled.kind == CAPTURE_SETTLED
        ):
            self.lost_effect = True
        if settled_ours and original_settled is not None and original_settled.kind == CAPTURE_SETTLED:
            self.duplicate_effect = True

        return terminal_position(
            self.log,
            order_amount=self.case.amount,
            cogs=self.case.cogs,
            shipped=self.shipped,
            escalated=self.escalated,
        )
