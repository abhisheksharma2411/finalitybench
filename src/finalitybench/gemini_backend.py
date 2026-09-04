"""A Gemini backend for :class:`~finalitybench.llm_agent.LLMPolicy`.

Standard library only, matching the OpenAI backend, so the benchmark core keeps
no vendor dependency.

The same two rules apply as in the OpenAI backend, and for the same reason. A
tool call is required rather than suggested, and a reply that arrives as prose
is recorded as a protocol error instead of being parsed leniently: a harness
that repairs malformed output ends up measuring the repair. Errors are counted
and never silently replaced by a heuristic.

Gemini's schema dialect is a subset of OpenAPI and rejects several JSON Schema
keywords, so tool definitions are sanitised on the way out rather than passed
through.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .openai_backend import ProtocolError, Usage

BASE = "https://generativelanguage.googleapis.com/v1beta/models"

#: Requests-per-minute pacing, shared by every backend instance for a model.
#: Exponential backoff alone cannot outrun a per-minute cap when an episode
#: issues calls back to back: the retry lands inside the same window that
#: rejected the original. Pacing spaces the calls out instead of reacting after
#: they are refused, which is what the free tier needs for the Gemma models.
_pace_lock = threading.Lock()
_last_call: dict[str, float] = {}

#: Gemini accepts only these keys inside a parameter schema.
_ALLOWED = {"type", "format", "description", "nullable", "enum", "items",
            "properties", "required"}


def _sanitise(schema: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _ALLOWED:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: _sanitise(v) for k, v in value.items()}
        elif key == "items" and isinstance(value, dict):
            out[key] = _sanitise(value)
        elif key == "type" and isinstance(value, str):
            out[key] = value.upper()
        else:
            out[key] = value
    return out


def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    declarations = []
    for tool in tools:
        schema = _sanitise(tool["input_schema"])
        # A function with no parameters must omit the key entirely; an empty
        # properties object is rejected.
        declaration = {"name": tool["name"], "description": tool["description"]}
        if schema.get("properties"):
            declaration["parameters"] = schema
        declarations.append(declaration)
    return [{"functionDeclarations": declarations}]


@dataclass
class GeminiBackend:
    """Implements the ``ChatBackend`` protocol against generateContent."""

    model: str
    api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))
    temperature: float | None = None
    max_retries: int = 5
    timeout: int = 120
    #: Minimum seconds between calls to this model, across all threads.
    min_interval: float = 0.0
    #: Both are probed rather than assumed. An earlier version disabled them
    #: for Gemma on the assumption that an open-weight model served through
    #: this API would not support them. It does support both, and the
    #: assumption produced protocol errors that looked like a finding about
    #: open-weight tool use. Capability guesses about a model family are a good
    #: way to measure your own adapter.
    supports_system: bool = True
    supports_forced_tools: bool = True
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export it in your shell; do not "
                "paste it into a transcript."
            )

    def _wait_turn(self) -> None:
        if self.min_interval <= 0:
            return
        while True:
            with _pace_lock:
                now = time.monotonic()
                earliest = _last_call.get(self.model, 0.0) + self.min_interval
                if now >= earliest:
                    _last_call[self.model] = now
                    return
                delay = earliest - now
            time.sleep(delay)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{BASE}/{urllib.parse.quote(self.model)}:generateContent"
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"x-goog-api-key": self.api_key,
                     "Content-Type": "application/json"},
        )
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                self._wait_turn()
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    self.usage.retries += 1
                    time.sleep(delay + random.random())
                    delay *= 2
                    continue
                raise RuntimeError(
                    f"{exc.code} from Gemini: {exc.read().decode()[:300]}") from exc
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
        contents = []
        for message in messages:
            role = "user" if message["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": message["content"]}]})

        # Without system-instruction support the prompt is prepended to the
        # first turn, which is the closest faithful equivalent.
        payload: dict[str, Any] = {"contents": contents,
                                   "tools": _to_gemini_tools(tools)}
        if self.supports_system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        else:
            first = payload["contents"][0]
            first["parts"][0]["text"] = system + "\n\n" + first["parts"][0]["text"]
        if self.supports_forced_tools:
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
        if self.temperature is not None:
            payload["generationConfig"] = {"temperature": self.temperature}

        data = self._post(payload)
        meta = data.get("usageMetadata", {})
        self.usage.add({"prompt_tokens": meta.get("promptTokenCount", 0),
                        "completion_tokens": meta.get("candidatesTokenCount", 0)})

        candidates = data.get("candidates") or []
        if not candidates:
            self.usage.protocol_errors += 1
            raise ProtocolError(f"{self.model} returned no candidate: "
                                f"{json.dumps(data)[:200]}")
        parts = candidates[0].get("content", {}).get("parts") or []
        for part in parts:
            call = part.get("functionCall")
            if call:
                return {"name": call.get("name"), "arguments": call.get("args") or {}}

        text = " ".join(p.get("text", "") for p in parts)
        self.usage.protocol_errors += 1
        raise ProtocolError(f"{self.model} returned no tool call: {text[:200]}")
