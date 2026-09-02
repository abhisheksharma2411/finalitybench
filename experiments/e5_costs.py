"""E5 -- are the conclusions an artefact of the cost constants?

Three numbers decide what the oracle calls expensive: the cost of goods, the
dispute fee, and the cost of handing a case to a human.  They were chosen to be
defensible rather than measured, so the honest thing is to move them and see
what survives.

What is being tested is the *ranking*, not the magnitudes.  Magnitudes must
move -- doubling the dispute fee doubles part of the loss by definition.  A
conclusion is only safe if the order of the policies holds across the sweep.
"""

from __future__ import annotations

import itertools

from _common import banner, provenance, save

from finalitybench import config
from finalitybench.faults import FaultProfile
from finalitybench.policies import default_policies
from finalitybench.runner import evaluate, summarize
from finalitybench.tasks import build_corpus
from finalitybench.world import EVAL_SEEDS

COGS_RATES = (0.40, 0.50, 0.60, 0.70, 0.80)
DISPUTE_COSTS = (1000, 2500, 5000)
ESCALATION_COSTS = (600, 1800, 3600)


def ranking(corpus, profile):
    grades = evaluate(default_policies(), corpus, profile=profile, seeds=EVAL_SEEDS)
    rows = [(p.name, summarize(grades, p.name).mean_excess) for p in default_policies()]
    rows.sort(key=lambda r: r[1])
    return rows


def main() -> None:
    banner("E5 sensitivity to the cost constants")
    profile = FaultProfile()
    base = (config.COGS_RATE, config.DISPUTE_COST, config.ESCALATION_COST)

    corpus = build_corpus(n_tasks=320)
    baseline = ranking(corpus, profile)
    baseline_order = [name for name, _ in baseline]
    print("  baseline order: " + " < ".join(baseline_order))

    rows = []
    try:
        for cogs, dispute, escalation in itertools.product(
            COGS_RATES, DISPUTE_COSTS, ESCALATION_COSTS
        ):
            config.COGS_RATE = cogs
            config.DISPUTE_COST = dispute
            config.ESCALATION_COST = escalation
            # The corpus is rebuilt because cost of goods is baked into a case.
            swept = build_corpus(n_tasks=320)
            order = ranking(swept, profile)
            names = [name for name, _ in order]
            rows.append({
                "cogs_rate": cogs,
                "dispute_cost": dispute,
                "escalation_cost": escalation,
                "order": names,
                "matches_baseline": names == baseline_order,
                "means": {name: value for name, value in order},
            })
    finally:
        config.COGS_RATE, config.DISPUTE_COST, config.ESCALATION_COST = base

    stable = sum(1 for r in rows if r["matches_baseline"])
    # A weaker and more useful claim than "the whole order never moves": does
    # the finality-gated runtime stay ahead of every policy that does not gate?
    ungated = {"random", "optimistic", "eager", "majority", "rule_based", "react", "reflection"}
    gate_wins = sum(
        1 for r in rows
        if all(r["means"]["transactional"] <= r["means"][u] for u in ungated)
    )
    print(f"  identical ranking in {stable}/{len(rows)} configurations")
    print(f"  finality gate ahead of every ungated policy in {gate_wins}/{len(rows)}")

    save("e5_costs", {
        "provenance": provenance(experiment="e5_costs"),
        "baseline": {"cogs_rate": base[0], "dispute_cost": base[1],
                     "escalation_cost": base[2], "order": baseline_order},
        "grid": {"cogs_rates": list(COGS_RATES), "dispute_costs": list(DISPUTE_COSTS),
                 "escalation_costs": list(ESCALATION_COSTS)},
        "n_configurations": len(rows),
        "identical_ranking": stable,
        "gate_ahead_of_all_ungated": gate_wins,
        "rows": rows,
    })


if __name__ == "__main__":
    main()
