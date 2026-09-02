"""E6 -- is the reference actually the best a finality oracle can do?

Excess loss is measured against ``FinalityOracle``.  If some other plan beat it
the metric would be meaningless, so this searches the plan space exhaustively
on a sample of tasks and reports every plan that does better.

The search covers plans of the shape

    wait(w1) -> [retry with the original key | retry with a fresh key | -] ->
    wait(w2) -> one terminal action

over a grid of wait times, which is the space the reference itself lives in.
Any plan found to beat the reference is reported rather than explained away:
the ``late_chargeback`` archetype is expected to produce some, because there
the correct decision is punished by a fact that had not happened when it was
made, and a policy that refuses to ship avoids it by accident.
"""

from __future__ import annotations

import random

from _common import banner, provenance, save

from finalitybench.config import STEP_BUDGET
from finalitybench.env import Action, Environment
from finalitybench.faults import FaultProfile
from finalitybench.policies import FinalityOracle
from finalitybench.runner import run_episode
from finalitybench.tasks import build_corpus

WAITS = (0, 60, 120, 180, 240, 300, 360, 420, 480)
TERMINALS = ("ship", "close", "escalate", "write_off", "refund")
SAMPLE = 40


def enumerate_plans(case):
    keys = (None, case.pending_ref, "fresh-key")
    for w1 in WAITS:
        for key in keys:
            for w2 in WAITS:
                for terminal in TERMINALS:
                    yield (w1, key, w2, terminal)


def execute(case, plan, profile, seed):
    w1, key, w2, terminal = plan
    env = Environment(case, profile=profile, seed=seed)
    if w1:
        env.step(Action("wait", {"ticks": w1}))
    if key is not None:
        env.step(Action("retry_capture", {"idem_key": key}))
    if w2 and not env.done:
        env.step(Action("wait", {"ticks": w2}))
    if not env.done and env.steps < STEP_BUDGET:
        args = {"amount": case.amount} if terminal == "refund" else (
            {"reason": "search"} if terminal == "escalate" else {})
        env.step(Action(terminal, args))
    return env.finalize()


def main() -> None:
    banner("E6 is the reference optimal?")
    corpus = build_corpus(n_tasks=320)
    profile = FaultProfile()
    rng = random.Random(4242)
    sample = rng.sample(corpus.cases, SAMPLE)

    beaten = []
    checked = 0
    plans_per_task = 0
    for case in sample:
        _, reference = run_episode(FinalityOracle(), case, profile, 0)
        best_value, best_plan = reference.value, None
        plans_per_task = 0
        for plan in enumerate_plans(case):
            plans_per_task += 1
            value = execute(case, plan, profile, 0).value
            if value > best_value:
                best_value, best_plan = value, plan
        checked += 1
        if best_plan is not None:
            beaten.append({
                "task_id": case.task_id,
                "archetype": case.archetype,
                "outcome": case.outcome,
                "reference_value": reference.value,
                "best_value": best_value,
                "gain": best_value - reference.value,
                "plan": {"wait1": best_plan[0], "key": best_plan[1],
                         "wait2": best_plan[2], "terminal": best_plan[3]},
            })

    by_archetype: dict[str, int] = {}
    for row in beaten:
        by_archetype[row["archetype"]] = by_archetype.get(row["archetype"], 0) + 1

    print(f"  searched {plans_per_task} plans on each of {checked} tasks")
    print(f"  reference beaten on {len(beaten)}/{checked} tasks")
    for name, count in sorted(by_archetype.items()):
        print(f"     {name:22s} {count}")

    save("e6_oracle", {
        "provenance": provenance(experiment="e6_oracle"),
        "corpus": corpus.stats(),
        "sample_size": SAMPLE,
        "plans_per_task": plans_per_task,
        "tasks_checked": checked,
        "tasks_where_reference_beaten": len(beaten),
        "beaten_by_archetype": by_archetype,
        "detail": beaten,
    })


if __name__ == "__main__":
    main()
