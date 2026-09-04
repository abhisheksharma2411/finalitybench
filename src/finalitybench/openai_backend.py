"""An OpenAI-compatible backend for :class:`~finalitybench.llm_agent.LLMPolicy`.

Uses the standard library only, so the benchmark core stays dependency-free and
a reviewer can run the model arm without installing a vendor SDK.

Two decisions worth stating, because both affect what the numbers mean.

*Tool calls are required, not suggested.* The request sets
``tool_choice="required"``. A reply that contains prose instead of a call is
recorded as a protocol error and the episode is abandoned, rather than being
parsed leniently or retried until it complies. A benchmark that quietly repairs
malformed output measures the repair.

*Errors are counted, never substituted.* Rate limits and transient server
errors are retried with backoff, but a run that ends in failure is reported as
a failure. Nothing falls back to a heuristic policy.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

API_URL = "https://api.openai.com/v1/chat/completions"


class ProtocolError(RuntimeError):
    """The model replied without a usable tool call."""


@dataclass
class Usage:
    """Token and cost bookkeeping, reported alongside every result."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    protocol_errors: int = 0

    def add(self, usage: dict[str, Any]) -> None:
        self.calls += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "retries": self.retries,
            "protocol_errors": self.protocol_errors,
        }


def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the adapter's tool schema into OpenAI's function format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


@dataclass
class OpenAIBackend:
    """Implements the ``ChatBackend`` protocol against the chat completions API."""

    model: str
    api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    temperature: float | None = None
    max_retries: int = 5
    timeout: int = 120
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it in your shell; do not "
                "paste it into a transcript."
            )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            API_URL, data=body,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
        )
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    self.usage.retries += 1
                    time.sleep(delay + random.random())
                    delay *= 2
                    continue
                raise RuntimeError(
                    f"{exc.code} from OpenAI: {exc.read().decode()[:300]}") from exc
            except urllib.error.URLError:
                if attempt < self.max_retries - 1:
                    self.usage.retries += 1
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise RuntimeError("exhausted retries")

    def complete(self, system: str, messages: list[dict[str, str]],
                 tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "tools": _to_openai_tools(tools),
            "tool_choice": "required",
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        data = self._post(payload)
        self.usage.add(data.get("usage", {}))

        choice = data["choices"][0]["message"]
        calls = choice.get("tool_calls") or []
        if not calls:
            self.usage.protocol_errors += 1
            raise ProtocolError(
                f"{self.model} returned no tool call: "
                f"{(choice.get('content') or '')[:200]}")
        call = calls[0]["function"]
        try:
            arguments = json.loads(call.get("arguments") or "{}")
        except json.JSONDecodeError as exc:
            self.usage.protocol_errors += 1
            raise ProtocolError(
                f"{self.model} produced unparseable arguments: "
                f"{call.get('arguments','')[:200]}") from exc
        return {"name": call["name"], "arguments": arguments}
