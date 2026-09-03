"""E2 -- which fault family costs what.

Two sweeps over the same corpus.  ``only`` enables one family at a time and
measures what it alone does; ``without`` enables everything except one and
measures what removing it recovers.  Running both matters because the families
interact: a delayed delivery that is also duplicated is not the sum of the two.
"""

from __future__ import annotations

import itertools

from _common import banner, provenance, save

from finalitybench.faults import FAULT_FAMILIES, PROFILE_FAMILIES, FaultProfile
from finalitybench.policies import default_policies
from finalitybench.runner import evaluate, summarize
from finalitybench.store import open_store
from finalitybench.tasks import build_corpus
from finalitybench.world import EVAL_SEEDS

REPORTED = ("eager", "majority", "rule_based", "react", "reflection", "transactional")


def arm(corpus, profile, label):
    grades = evaluate(default_policies(), corpus, profile=profile, seeds=EVAL_SEEDS)
    return grades, {
        "label": label,
        "families": sorted(profile.families),
        "policies": {p: summarize(grades, p).as_dict() for p in REPORTED},
    }


def main() -> None:
    banner("E2 fault-family ablation")
    corpus = build_corpus(n_tasks=320)
    store = open_store()
    arms = []

    # How often each family actually fires, so a flat ablation row can be told
    # apart from a family that never happens.
    from finalitybench.env import Environment
    firing = {f: 0 for f in FAULT_FAMILIES}
    episodes = 0
    for case in corpus.cases:
        for seed in EVAL_SEEDS:
            env = Environment(case, profile=FaultProfile(), seed=seed)
            for k, v in env.schedule.fired.items():
                firing[k] += v
            episodes += 1
    firing = {k: v / episodes for k, v in firing.items()}
    print("  firings/episode: " + "  ".join(f"{k}={v:.2f}" for k, v in firing.items()))

    # LATE_REVERSAL lives in the corpus, not the profile, so it is ablated by
    # dropping the archetype that carries it.
    from finalitybench.tasks import Corpus
    without_cb = Corpus(corpus.split, corpus.master_seed)
    without_cb.cases = [c for c in corpus.cases if c.archetype != "late_chargeback"]
    g_with = evaluate(default_policies(), corpus, profile=FaultProfile(), seeds=EVAL_SEEDS)
    g_without = evaluate(default_policies(), without_cb, profile=FaultProfile(), seeds=EVAL_SEEDS)
    late_reversal = {
        "n_removed": len(corpus.cases) - len(without_cb.cases),
        "policies": {
            p: {"with": summarize(g_with, p).mean_excess,
                "without": summarize(g_without, p).mean_excess}
            for p in REPORTED
        },
    }

    for label, profile in [("none", FaultProfile.none()), ("all", FaultProfile())]:
        grades, row = arm(corpus, profile, label)
        store.put_grades(f"e2-{label}", "e2_ablation", corpus.split, label, grades)
        arms.append(row)
        print(f"  {label:24s} transactional mean=${row['policies']['transactional']['mean_excess']/100:8.2f}"
              f"  react mean=${row['policies']['react']['mean_excess']/100:8.2f}")

    # Pairwise cells. A difference between "loss only" and "the full profile
    # minus loss" shows non-additivity between loss and everything else; it
    # does not isolate a loss-by-delay interaction. That needs the 2x2, so the
    # 2x2 is here.
    for a, b in itertools.combinations(PROFILE_FAMILIES, 2):
        label = f"only:{a}+{b}"
        grades, row = arm(corpus, FaultProfile.only(a, b), label)
        store.put_grades(f"e2-{label}", "e2_ablation", corpus.split, label, grades)
        arms.append(row)

    for family in PROFILE_FAMILIES:
        for kind, profile in [(f"only:{family}", FaultProfile.only(family)),
                              (f"without:{family}", FaultProfile.all_but(family))]:
            grades, row = arm(corpus, profile, kind)
            store.put_grades(f"e2-{kind}", "e2_ablation", corpus.split, kind, grades)
            arms.append(row)
            print(f"  {kind:24s} transactional mean=${row['policies']['transactional']['mean_excess']/100:8.2f}"
                  f"  react mean=${row['policies']['react']['mean_excess']/100:8.2f}")

    # Interaction between two families, from the 2x2:
    #   I(a,b) = [v(a+b) - v(0)] - ([v(a) - v(0)] + [v(b) - v(0)])
    by_label = {a["label"]: a for a in arms}
    interactions = []
    for a, b in itertools.combinations(PROFILE_FAMILIES, 2):
        pair = by_label.get(f"only:{a}+{b}")
        if pair is None:
            continue
        for policy in REPORTED:
            base = by_label["none"]["policies"][policy]["mean_excess"]
            ea = by_label[f"only:{a}"]["policies"][policy]["mean_excess"] - base
            eb = by_label[f"only:{b}"]["policies"][policy]["mean_excess"] - base
            eab = pair["policies"][policy]["mean_excess"] - base
            interactions.append({"a": a, "b": b, "policy": policy,
                                 "effect_a": ea, "effect_b": eb, "effect_ab": eab,
                                 "interaction": eab - (ea + eb)})
    strongest = sorted(interactions, key=lambda r: -abs(r["interaction"]))[:8]
    print("  strongest pairwise interactions (cents):")
    for r in strongest:
        print(f"    {r['policy']:14s} {r['a']}+{r['b']:16s} "
              f"a={r['effect_a']/100:7.2f} b={r['effect_b']/100:7.2f} "
              f"ab={r['effect_ab']/100:7.2f} I={r['interaction']/100:+7.2f}")

    save("e2_ablation", {
        "provenance": provenance(experiment="e2_ablation"),
        "corpus": corpus.stats(),
        "seeds": list(EVAL_SEEDS),
        "families": list(PROFILE_FAMILIES),
        "all_families": list(FAULT_FAMILIES),
        "firing_rates": firing,
        "late_reversal": late_reversal,
        "reported_policies": list(REPORTED),
        "interactions": interactions,
        "arms": arms,
    })


if __name__ == "__main__":
    main()
