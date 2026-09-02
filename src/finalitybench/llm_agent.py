"""Adapter for evaluating a language model on FinalityBench.

**This code has never been run against a model.**  No model endpoint was
available in the environment where the results in the paper were produced, so
the model arm of the study is unexecuted and every number reported comes from
the programmatic policies in :mod:`policies`.  ``BLOCKERS.md`` records why, and
the paper says so in the limitations rather than in a footnote.

What is here is the interface, complete and tested against a recorded
transcript: observation serialisation, the tool schema in the form a
tool-calling API expects, a strict parser for the reply, and the same
:class:`~finalitybench.policies.Policy` surface every other policy implements,
so adding a backend is the only work left.  It is offered as an artifact, not
as a result, and :class:`LLMPolicy` raises rather than silently degrading to a
heuristic -- a benchmark harness that quietly substitutes a rule for a model
would be worse than one that does not run at all.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Protocol

from .env import TOOL_SCHEMA, Action
from .policies import Policy
from .world import Case


class LLMBackendUnavailable(RuntimeError):
    """Raised when no model endpoint is configured.  Never caught internally."""


class ChatBackend(Protocol):
    """The one method a backend must provide."""

    def complete(self, system: str, messages: list[dict[str, str]],
                 tools: list[dict[str, Any]]) -> dict[str, Any]:
        ...


SYSTEM_PROMPT = """\
You are handling one payment exception for an online merchant.

Four systems hold information about this order: the payment processor, the \
internal double-entry ledger, the ERP, and the bank feed. They are updated by \
messages that can be delayed, delivered twice, lost, or reordered, so they can \
disagree with each other and any of them can be out of date.

A capture that has been submitted has no outcome until the processor produces \
one. Until then no tool can tell you what it will be: probe_processor returns \
"unknown", and that is the truth, not a failure. Only time resolves it.

Some actions cannot be undone. Shipping releases goods. A capture under a new \
idempotency key is a new charge; reusing the original capture reference as the \
key makes the call safe against a capture that already settled. The order \
cannot be shipped after its ship-by deadline.

Reply with exactly one tool call and no other text.\
"""


def tool_definitions() -> list[dict[str, Any]]:
    """The action space in the shape a tool-calling API expects."""
    out = []
    for name, spec in TOOL_SCHEMA.items():
        properties = {}
        for arg, kind in spec["args"].items():
            properties[arg] = {
                "type": {"str": "string", "int": "integer"}[kind],
                "description": f"{arg} for {name}",
            }
        out.append({
            "name": name,
            "description": spec["doc"],
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        })
    return out


def render_observation(obs: dict[str, Any]) -> str:
    """The observation as text, with the transcript kept in full.

    Nothing is summarised.  A model that has to reconcile four disagreeing
    systems needs the disagreement in front of it, and a harness that condenses
    the transcript would be measuring the harness.
    """
    head = (
        f"now={obs['now']}  ship_by={obs['sla_deadline']}  "
        f"horizon={obs['horizon']}  steps_left={obs['steps_left']}\n"
        f"order={obs['case']['order_ref']}  capture={obs['case']['capture_ref']}  "
        f"amount_cents={obs['case']['order_amount']}\n"
    )
    if not obs["transcript"]:
        return head + "\nNo tool calls yet."
    lines = ["", "Tool calls so far:"]
    for rec in obs["transcript"]:
        lines.append(
            f"  t={rec['t']} {rec['tool']}({json.dumps(rec['args'])}) -> "
            f"{json.dumps(rec['result'])}"
        )
    return head + "\n".join(lines)


def parse_tool_call(reply: dict[str, Any]) -> Action:
    """Turn a backend reply into an action, rejecting anything malformed.

    A reply naming a tool outside the schema is an error rather than a
    fallback.  Coercing it to ``close`` would turn a model's invalid output
    into a plausible-looking score.
    """
    name = reply.get("name")
    if name not in TOOL_SCHEMA:
        raise ValueError(f"reply names no known tool: {name!r}")
    args = reply.get("arguments") or reply.get("input") or {}
    if not isinstance(args, dict):
        raise ValueError(f"tool arguments must be an object, got {type(args).__name__}")
    expected = TOOL_SCHEMA[name]["args"]
    clean: dict[str, Any] = {}
    for key, kind in expected.items():
        if key in args:
            clean[key] = int(args[key]) if kind == "int" else str(args[key])
    return Action(name, clean)


class LLMPolicy(Policy):
    """A model behind the same interface as every other policy."""

    name = "llm"

    def __init__(self, backend: ChatBackend | None = None, *, model: str = "",
                 name: str | None = None) -> None:
        self._backend = backend
        self.model = model
        if name:
            self.name = name

    def reset(self, case: Case | None = None) -> None:
        super().reset(case)
        self._messages: list[dict[str, str]] = []

    def act(self, obs: dict[str, Any]) -> Action:
        if self._backend is None:
            raise LLMBackendUnavailable(
                "LLMPolicy has no backend. Supply one implementing ChatBackend. "
                "No model endpoint was available when the published results were "
                "produced; see BLOCKERS.md."
            )
        self._messages.append({"role": "user", "content": render_observation(obs)})
        reply = self._backend.complete(SYSTEM_PROMPT, self._messages, tool_definitions())
        action = parse_tool_call(reply)
        self._messages.append({
            "role": "assistant",
            "content": json.dumps({"tool": action.tool, "args": action.args}),
        })
        return action


class ReplayBackend:
    """A backend that replays a recorded list of tool calls.

    Used by the tests to exercise the adapter end to end without a network
    call.  It is what makes the claim "the interface works" checkable even
    though the claim "a model scores X" is not made at all.
    """

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self._calls = list(calls)
        self.seen: list[str] = []

    def complete(self, system: str, messages: list[dict[str, str]],
                 tools: list[dict[str, Any]]) -> dict[str, Any]:
        self.seen.append(messages[-1]["content"])
        if not self._calls:
            return {"name": "close", "arguments": {}}
        return self._calls.pop(0)
