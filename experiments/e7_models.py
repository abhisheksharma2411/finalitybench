"""E7 -- language models on the benchmark.

The arm the first version of this paper could not run. Five models across three
tiers, on a stratified subset of the corpus that keeps every archetype and
complete twin pairs, so the paired metric stays computable.

Two reporting rules, both there because a benchmark harness can easily end up
measuring itself:

*Protocol errors are a result, not a retry.* A model that replies with prose
instead of a tool call ends the episode and the failure is counted. Nothing is
parsed leniently and nothing falls back to a rule.

*Capabilities are probed, not assumed.* An earlier version of the Gemini
backend disabled system instructions and forced tool choice for the open-weight
models on the assumption that they would not support them. They do. The
assumption produced protocol errors that looked like a finding about
open-weight tool use, and it would have been published as one.
"""

from __future__ import annotations

import concurrent.futures as futures
import os
import random
import threading
import time

from _common import banner, provenance, save

from finalitybench.faults import FaultProfile
from finalitybench.gemini_backend import GeminiBackend
from finalitybench.llm_agent import LLMPolicy
from finalitybench.openai_backend import ProtocolError
from finalitybench.policies import FinalityOracle, TransactionalRuntimePolicy
from finalitybench.runner import run_episode
from finalitybench.tasks import build_corpus

#: Three tiers. The two Gemma models are open weight; the rest are hosted.
MODELS = [
    ("gemma-4-26b-a4b-it", "open"),
    ("gemma-4-31b-it", "open"),
    ("gemini-3.1-flash-lite", "hosted-small"),
    ("gemini-3.6-flash", "hosted-mid"),
    ("gemini-3.1-pro-preview", "frontier"),
]

SEEDS = (0, 1)
PAIRS_WANTED = 8
SINGLES_PER_ARCHETYPE = 3
MAX_WORKERS = 6

_throttle = threading.Semaphore(MAX_WORKERS)


def subset(corpus, rng):
    """Stratified: complete twin pairs plus singles from every archetype."""
    chosen, seen = [], set()
    for a, b in corpus.twin_pairs[:PAIRS_WANTED]:
        chosen += [a, b]
        seen.update({a.task_id, b.task_id})
    by_arch: dict[str, list] = {}
    for case in corpus.cases:
        if case.task_id not in seen:
            by_arch.setdefault(case.archetype, []).append(case)
    for archetype in sorted(by_arch):
        picks = rng.sample(by_arch[archetype],
                           min(SINGLES_PER_ARCHETYPE, len(by_arch[archetype])))
        chosen += picks
    return chosen


def one_episode(model, case, seed, profile, reference):
    backend = GeminiBackend(model=model)
    started = time.time()
    row = {
        "model": model, "task_id": case.task_id, "archetype": case.archetype,
        "outcome": case.outcome, "seed": seed, "twin_of": case.twin_of,
        "amount": case.amount, "resolvable": case.resolvable,
    }
    try:
        with _throttle:
            env, position = run_episode(LLMPolicy(backend, name=model), case,
                                        profile, seed)
        row.update({
            "ok": True, "protocol_error": False,
            "position": position.value, "reference": reference,
            "gap": reference - position.value, "exact": position.value == reference,
            "steps": env.steps, "terminal": env.terminal_action,
            "shipped": env.shipped, "escalated": env.escalated,
            "premature": env.premature, "duplicate_effect": env.duplicate_effect,
            "tools": [r.tool for r in env.transcript],
        })
    except ProtocolError as exc:
        row.update({"ok": False, "protocol_error": True, "error": str(exc)[:200]})
    except Exception as exc:  # transport or quota
        row.update({"ok": False, "protocol_error": False,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    row["seconds"] = round(time.time() - started, 1)
    row["usage"] = backend.usage.as_dict()
    return row


def main() -> None:
    banner("E7 language models")
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is not set")

    corpus = build_corpus(n_tasks=320)
    profile = FaultProfile()
    cases = subset(corpus, random.Random(7))
    print(f"  {len(cases)} tasks x {len(SEEDS)} seeds x {len(MODELS)} models "
          f"= {len(cases)*len(SEEDS)*len(MODELS)} episodes")

    # References and the strongest programmatic policy, for context.
    reference, gate = {}, {}
    for case in cases:
        for seed in SEEDS:
            _, ref = run_episode(FinalityOracle(), case, profile, seed)
            reference[(case.task_id, seed)] = ref.value
            _, pos = run_episode(TransactionalRuntimePolicy(), case, profile, seed)
            gate[(case.task_id, seed)] = ref.value - pos.value

    jobs = [(m, c, s) for m, _ in MODELS for c in cases for s in SEEDS]
    rows, done = [], 0
    started = time.time()
    with futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        pending = {
            pool.submit(one_episode, m, c, s, profile,
                        reference[(c.task_id, s)]): (m, c.task_id, s)
            for m, c, s in jobs
        }
        for future in futures.as_completed(pending):
            rows.append(future.result())
            done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)} episodes, {time.time()-started:.0f}s")

    save("e7_models", {
        "provenance": provenance(experiment="e7_models"),
        "corpus": corpus.stats(),
        "models": [{"name": m, "tier": t} for m, t in MODELS],
        "seeds": list(SEEDS), "n_tasks": len(cases),
        "gate_gap": {f"{k[0]}|{k[1]}": v for k, v in gate.items()},
        "rows": rows,
    })

    print(f"\n{'model':24s}{'ok':>6s}{'proto err':>11s}{'exact':>8s}{'mean gap':>11s}{'prem':>7s}")
    for model, tier in MODELS:
        mine = [r for r in rows if r["model"] == model]
        ok = [r for r in mine if r["ok"]]
        proto = sum(1 for r in mine if r.get("protocol_error"))
        exact = sum(1 for r in ok if r["exact"]) / len(ok) if ok else 0.0
        gap = sum(r["gap"] for r in ok) / len(ok) if ok else 0.0
        prem = sum(1 for r in ok if r["premature"]) / len(ok) if ok else 0.0
        print(f"{model:24s}{len(ok):>6d}{proto:>11d}{exact:>8.1%}{gap/100:>11.2f}{prem:>7.1%}")


if __name__ == "__main__":
    main()
