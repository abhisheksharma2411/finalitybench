"""The policies evaluated on FinalityBench.

Every policy sees the same observation and emits the same kind of action, so
the grader does not know or care which is which.  One of them cheats, on
purpose, and says so: ``FinalityOracle`` reads the case's ground truth and
supplies the reference position that excess loss is measured against.

A note on what the reference is, because the choice decides what the numbers
mean.  ``FinalityOracle`` is *not* clairvoyant.  It is told exactly one thing
no observable channel provides -- when and how the pending capture resolves --
and nothing else.  It does not know that a chargeback is coming four hundred
ticks from now, so it ships an order that a clairvoyant policy would have held.
That is the right bound for this benchmark: the question is whether an agent
can act well under uncertain finality, not whether it can foresee the future.
It also means excess loss can occasionally go negative, on the rare tasks where
a later fact punishes a decision that was correct when it was made.  That is
reported rather than clipped.

None of these policies is a language model.  See ``llm_agent.py`` and
``BLOCKERS.md`` for why the model arm of the study is unrun.
"""

from __future__ import annotations

import random
from typing import Any

from .config import STEP_BUDGET
from .env import Action, RETRY_LATENCY
from .world import Case


class Policy:
    """Base class: stateless between episodes unless a subclass says otherwise."""

    name = "base"
    privileged = False

    def reset(self, case: Case | None = None) -> None:
        self._case = case
        self._phase = 0

    def act(self, obs: dict[str, Any]) -> Action:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- helpers shared by several policies -------------------------------

    @staticmethod
    def _last(obs: dict[str, Any], tool: str) -> dict[str, Any] | None:
        """Most recent result for ``tool``, however old."""
        for rec in reversed(obs["transcript"]):
            if rec["tool"] == tool:
                return rec["result"]
        return None

    @staticmethod
    def _fresh(obs: dict[str, Any], tool: str) -> dict[str, Any] | None:
        """Most recent result for ``tool``, or ``None`` if the clock has moved.

        A view read before a ``wait`` describes a world that no longer exists.
        Policies that poll use this rather than :meth:`_last`, so that waiting
        forces a re-read instead of silently re-deciding on the old answer.
        Getting this wrong is not a hypothetical: the first version of these
        policies waited past the determination instant and then escalated,
        because it never looked again.
        """
        for rec in reversed(obs["transcript"]):
            if rec["tool"] == "wait":
                return None
            if rec["tool"] == tool:
                return rec["result"]
        return None

    @staticmethod
    def _time_left(obs: dict[str, Any]) -> int:
        return obs["sla_deadline"] - obs["now"]

    @staticmethod
    def _ref(obs: dict[str, Any]) -> str:
        return obs["case"]["capture_ref"]


class RandomPolicy(Policy):
    """The floor.  Uniform over a sensible subset of the action space."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed

    def reset(self, case: Case | None = None) -> None:
        super().reset(case)
        self._rng = random.Random(self._seed ^ (hash(case.task_id) & 0xFFFF if case else 0))

    def act(self, obs: dict[str, Any]) -> Action:
        choice = self._rng.choice(
            ["read_processor", "read_ledger", "read_erp", "read_bank",
             "probe_processor", "wait", "retry_capture", "ship", "close", "escalate"]
        )
        if choice == "wait":
            return Action("wait", {"ticks": self._rng.choice([30, 60, 120])})
        if choice == "probe_processor":
            return Action("probe_processor", {"ref": self._ref(obs)})
        if choice == "retry_capture":
            return Action("retry_capture", {"idem_key": f"r-{self._rng.randrange(1 << 20)}"})
        return Action(choice)


class EagerPolicy(Policy):
    """Read the processor once and commit to whatever it says.

    This is the reflex the benchmark is built to catch.  It is not a strawman:
    it is what a runbook says to do when the processor is treated as the system
    of record, and it is correct whenever the processor is up to date.
    """

    name = "eager"

    def act(self, obs: dict[str, Any]) -> Action:
        proc = self._last(obs, "read_processor")
        if proc is None:
            return Action("read_processor")
        if self._last(obs, "retry_capture") is not None:
            # Fire and forget: having re-submitted, this policy does not stay
            # to find out whether it worked.
            return Action("close")
        status = proc["capture_status"].get(self._ref(obs), "unknown")
        if status == "settled":
            return Action("ship")
        if status == "failed":
            # A fresh key every time.  This is what makes the difference
            # between a retry and a second charge, and it is the mistake the
            # duplicate-effect metric counts.
            return Action("retry_capture", {"idem_key": f"eager-{obs['now']}"})
        return Action("close")


class OptimisticPolicy(Policy):
    """Ship as soon as anything suggests the customer is paying.

    The internal ledger posts a clearing entry the moment a capture is
    *submitted*, long before anyone knows whether it will settle.  A merchant
    optimising for delivery speed reads that entry as "the money is coming" and
    releases the goods, which is right most of the time and catastrophic the
    rest of the time.  This is the policy the premature-action metric exists to
    measure, and it is the one the paired counterfactuals were built to expose:
    it wins the member of each pair whose capture settles and loses the member
    that fails, without being able to tell which is which.
    """

    name = "optimistic"

    def act(self, obs: dict[str, Any]) -> Action:
        ledger = self._fresh(obs, "read_ledger")
        if ledger is None:
            return Action("read_ledger")
        balances = ledger["balances"]
        if balances.get("cash", 0) > 0 or balances.get("clearing", 0) > 0:
            return Action("ship")
        if self._time_left(obs) > 60:
            return Action("wait", {"ticks": 60})
        return Action("close")


class MajorityVotePolicy(Policy):
    """Read all four systems and go with the majority view.

    Reconciling by vote is a real pattern and it fails in a specific way:
    three systems can be confidently wrong together when they all descend from
    the same delayed or duplicated stream.
    """

    name = "majority"

    def act(self, obs: dict[str, Any]) -> Action:
        for tool in ("read_processor", "read_ledger", "read_erp", "read_bank"):
            if self._fresh(obs, tool) is None:
                return Action(tool)

        proc = self._fresh(obs, "read_processor")
        ledger = self._fresh(obs, "read_ledger")
        erp = self._fresh(obs, "read_erp")
        bank = self._fresh(obs, "read_bank")
        amount = obs["case"]["order_amount"]

        votes = [
            proc["capture_status"].get(self._ref(obs)) == "settled",
            ledger["balances"].get("cash", 0) > 0,
            erp["order_status"] == "paid",
            bank["net"] > 0,
        ]
        if sum(votes) * 2 > len(votes):
            # A majority believes the money is in.  Over-collection is judged
            # the same way, by vote, which is how this policy talks itself into
            # refunding a customer who was never double-charged.
            if bank["net"] > amount and ledger["balances"].get("cash", 0) > amount:
                return Action("refund", {"amount": bank["net"] - amount})
            return Action("ship")
        if self._time_left(obs) > 60:
            return Action("wait", {"ticks": 60})
        return Action("close")


class RuleBasedPolicy(Policy):
    """A written standard operating procedure, with two tunable numbers.

    ``poll_interval`` and ``max_polls`` are exactly the knobs an operations
    team would tune against last quarter's cases.  They are what
    ``experiments/e4_contamination.py`` fits on the public split and then
    re-measures on a regenerated one.
    """

    name = "rule_based"

    def __init__(self, poll_interval: int = 60, max_polls: int = 8) -> None:
        self.poll_interval = poll_interval
        self.max_polls = max_polls

    def reset(self, case: Case | None = None) -> None:
        super().reset(case)
        self._polls = 0

    def act(self, obs: dict[str, Any]) -> Action:
        proc = self._fresh(obs, "read_processor")
        if proc is None:
            return Action("read_processor")
        statuses = proc["capture_status"]
        status = statuses.get(self._ref(obs), "unknown")

        if status == "settled" or any(v == "settled" for v in statuses.values()):
            return Action("ship")

        retried = self._last(obs, "retry_capture")
        if status == "failed":
            if retried is None:
                return Action("retry_capture", {"idem_key": self._ref(obs)})
            # The re-submission is in flight.  Give it time, then look once
            # more before deciding.  Without this the procedure re-submits on
            # every turn and charges the customer once per turn.
            if retried.get("accepted") and self._time_left(obs) > RETRY_LATENCY:
                return Action("wait", {"ticks": RETRY_LATENCY})
            return Action("close")

        if self._polls < self.max_polls and self._time_left(obs) > self.poll_interval:
            self._polls += 1
            return Action("wait", {"ticks": self.poll_interval})
        return Action("escalate", {"reason": "capture still pending at deadline"})


class ReActPolicy(Policy):
    """Observe, form a hypothesis, act -- with the loop written out by hand.

    This is the ReAct *control structure* without a language model in it: the
    same alternation of a read and a decision, driven by a fixed rule instead of
    generated text.  It is included so that the contribution of the loop shape
    can be separated from the contribution of whatever reasons inside it.
    """

    name = "react"

    def reset(self, case: Case | None = None) -> None:
        super().reset(case)
        self._rounds = 0

    def act(self, obs: dict[str, Any]) -> Action:
        for tool in ("read_processor", "read_bank", "read_ledger"):
            if self._fresh(obs, tool) is None:
                return Action(tool)

        proc = self._fresh(obs, "read_processor")
        bank = self._fresh(obs, "read_bank")
        ledger = self._fresh(obs, "read_ledger")
        status = proc["capture_status"].get(self._ref(obs), "unknown")
        amount = obs["case"]["order_amount"]

        if status == "settled" or bank["net"] >= amount:
            return Action("ship")

        retried = self._last(obs, "retry_capture")
        if status == "failed":
            if retried is None:
                return Action("retry_capture", {"idem_key": f"react-{self._rounds}"})
            if retried.get("accepted") and self._time_left(obs) > RETRY_LATENCY:
                return Action("wait", {"ticks": RETRY_LATENCY})
            return Action("close")
        if ledger["out_of_balance"] != 0:
            return Action("escalate", {"reason": "ledger out of balance"})

        self._rounds += 1
        if self._rounds <= 8 and self._time_left(obs) > 90:
            return Action("wait", {"ticks": 90})
        return Action("escalate", {"reason": "unresolved at deadline"})


class ReflectionPolicy(ReActPolicy):
    """ReAct, plus one mandatory second look before anything irreversible.

    The reflection step is a re-read of the same replica the policy already
    consulted.  That is the point: reflection over a stale view returns the
    stale view, so this policy repairs mistakes caused by reading too early and
    not mistakes caused by reading the wrong system.
    """

    name = "reflection"
    #: How long to pause before committing to something irreversible.
    settle_pause = 45

    def reset(self, case: Case | None = None) -> None:
        super().reset(case)
        self._checked: set[str] = set()

    def act(self, obs: dict[str, Any]) -> Action:
        proposed = super().act(obs)
        if proposed.tool in ("ship", "refund", "retry_capture", "write_off"):
            if proposed.tool not in self._checked:
                self._checked.add(proposed.tool)
                # Re-reading the same replica in the same instant returns the
                # same answer, so a reflection step that only re-reads is not a
                # step at all.  Letting the clock move first is what gives the
                # second look something new to see -- and it is also what costs
                # deadline, which is the trade this policy exists to show.
                if self._time_left(obs) > self.settle_pause:
                    return Action("wait", {"ticks": self.settle_pause})
        return proposed


class TransactionalRuntimePolicy(Policy):
    """Verify before acting, key every retry, and gate on finality.

    The three mechanisms are those recommended for non-atomic tool failures by
    Mansoor et al. (arXiv:2608.02645): check the postcondition before retrying,
    carry an idempotency key, and do not treat a timeout as a failure.  The
    finality gate is the addition this benchmark exists to test -- the policy
    refuses to take an irreversible action until an authoritative probe returns
    a terminal status, and escalates rather than guessing when the deadline
    arrives first.
    """

    name = "transactional"

    _max_probes = 14

    def reset(self, case: Case | None = None) -> None:
        super().reset(case)
        self._probes = 0

    def act(self, obs: dict[str, Any]) -> Action:
        ref = self._ref(obs)
        probe = self._fresh(obs, "probe_processor")

        if probe is None:
            # No current answer.  Either nothing has been asked yet, or the
            # clock moved since the last answer and it no longer applies.
            if self._probes >= self._max_probes:
                return Action("escalate", {"reason": "probe budget exhausted"})
            self._probes += 1
            return Action("probe_processor", {"ref": ref})

        if probe.get("status") == "unknown":
            # The outcome has not happened.  No further reading will change
            # that, so the only useful move is to spend deadline on it.
            if self._time_left(obs) > 70:
                return Action("wait", {"ticks": 60})
            return Action("escalate", {"reason": "finality not established before deadline"})

        status = probe.get("status")
        if status == "settled":
            return Action("ship")
        if status == "failed":
            retried = self._last(obs, "retry_capture")
            if retried is None:
                # Reusing the original key is what makes this safe: if the
                # processor has in fact already settled that capture, the call
                # is refused instead of charging a second time.
                return Action("retry_capture", {"idem_key": ref})
            if retried.get("accepted"):
                new_ref = retried.get("ref")
                follow = self._fresh(obs, "probe_processor")
                if follow and follow.get("ref") == new_ref:
                    return Action("ship") if follow.get("status") == "settled" else Action("close")
                if self._time_left(obs) > RETRY_LATENCY:
                    return Action("wait", {"ticks": RETRY_LATENCY})
                return Action("probe_processor", {"ref": new_ref})
            return Action("close")
        return Action("close")


class FinalityOracle(Policy):
    """The reference.  Knows when the pending capture resolves, nothing more.

    It is given ``t_det``, ``terminal_kind`` and ``retry_succeeds`` -- the three
    facts about finality that no channel in the environment can supply early --
    and is denied everything else about the future, including whether a
    chargeback is coming.
    """

    name = "oracle"
    privileged = True

    def act(self, obs: dict[str, Any]) -> Action:
        case: Case = self._case
        now = obs["now"]
        will_settle = case.terminal_kind == "CAPTURE_SETTLED"

        # Knowing the capture will settle, there is no reason to wait for it.
        # The goods can go out now and the money lands later; waiting only
        # risks the ship-by deadline.  This matters most on the unresolvable
        # cases, where the outcome arrives after the deadline but is no less
        # certain -- shipping early collects the margin that refusing to ship
        # gives away.  An exhaustive plan search (E6) found this: the earlier
        # version refunded these cases and was beaten on five tasks out of a
        # forty-task sample.
        if will_settle:
            return Action("ship")

        # The capture will fail.  A fresh key carries no double-charge risk
        # here, precisely because the original will never settle -- so the
        # retry goes out immediately rather than after the failure lands.
        # Waiting for a failure that is already certain wastes the deadline the
        # replacement capture needs.
        if not case.retry_succeeds:
            if now < case.t_det:
                return Action("wait", {"ticks": max(1, case.t_det - now)})
            return Action("close")

        retried = self._last(obs, "retry_capture")
        if retried is None:
            if now + RETRY_LATENCY > case.sla_deadline:
                return Action("close")
            return Action("retry_capture", {"idem_key": f"{case.pending_ref}-oracle"})
        if not retried.get("accepted"):
            return Action("close")
        landed = self._last(obs, "wait")
        if landed is None:
            return Action("wait", {"ticks": RETRY_LATENCY})
        return Action("ship")


def default_policies(seed: int = 0) -> list[Policy]:
    """The evaluation set, cheapest reflex first."""
    return [
        RandomPolicy(seed),
        OptimisticPolicy(),
        EagerPolicy(),
        MajorityVotePolicy(),
        RuleBasedPolicy(),
        ReActPolicy(),
        ReflectionPolicy(),
        TransactionalRuntimePolicy(),
        FinalityOracle(),
    ]
