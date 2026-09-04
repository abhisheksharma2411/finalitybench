"""E1 -- the headline comparison.

Eight policies on the public split, five evaluation seeds each, full fault
profile.  Reports single-shot accuracy, pass^5, the excess-loss distribution
including its tail, the safety counters, and the paired-pair means.
"""

from __future__ import annotations

from _common import banner, provenance, save

from finalitybench.faults import FaultProfile
from finalitybench.policies import default_policies
from finalitybench.runner import (
    by_archetype,
    evaluate,
    paired_excess,
    pass_at_k,
    summarize,
)
from finalitybench.bootstrap import (
    bootstrap,
    exact_rate,
    mean_gap,
    paired_difference,
    pass_all_seeds,
    premature_rate,
)
from finalitybench.store import open_store
from finalitybench.tasks import build_corpus
from finalitybench.world import EVAL_SEEDS


def main() -> None:
    banner("E1 main evaluation")
    corpus = build_corpus(n_tasks=320)
    profile = FaultProfile()
    policies = default_policies()
    grades = evaluate(policies, corpus, profile=profile, seeds=EVAL_SEEDS)

    store = open_store()
    store.put_corpus(corpus)
    n = store.put_grades("e1", "e1_main", corpus.split, profile.label(), grades)
    print(f"  store={store.info().backend} rows={n}")

    # Twin pairs resample as one unit: the two members are two views of one
    # construction, not two independent draws.
    pair_of: dict[str, str] = {}
    for a, b in corpus.twin_pairs:
        pair_of[a.task_id] = a.task_id
        pair_of[b.task_id] = a.task_id
    by_policy: dict[str, list] = {}
    for g in grades:
        by_policy.setdefault(g.policy, []).append(g)

    rows = []
    for policy in policies:
        s = summarize(grades, policy.name)
        mine = by_policy[policy.name]
        rows.append({
            **s.as_dict(),
            "pass_at_k": pass_at_k(grades, policy.name, len(EVAL_SEEDS)),
            "paired": paired_excess(grades, corpus, policy.name),
            "by_archetype": by_archetype(grades, policy.name),
            "ci": {
                "exact_rate": bootstrap(mine, exact_rate, pair_of=pair_of).as_dict(),
                "mean_excess": bootstrap(mine, mean_gap, pair_of=pair_of).as_dict(),
                "pass_at_k": bootstrap(mine, pass_all_seeds, pair_of=pair_of).as_dict(),
                "premature_rate": bootstrap(mine, premature_rate, pair_of=pair_of).as_dict(),
            },
        })

    # Every policy against the finality gate, on a shared task resample.
    baseline = by_policy["transactional"]
    comparisons = {
        policy.name: paired_difference(baseline, by_policy[policy.name],
                                       mean_gap, pair_of=pair_of).as_dict()
        for policy in policies if policy.name != "transactional"
    }

    payload = {
        "provenance": provenance(experiment="e1_main"),
        "corpus": corpus.stats(),
        "profile": {"label": profile.label(), "intensity": profile.intensity},
        "seeds": list(EVAL_SEEDS),
        "n_grades": len(grades),
        "store": store.info().as_dict(),
        "policies": rows,
        "gate_vs_others_mean_gap": comparisons,
        "bootstrap": {"units": "task, twin pairs collapsed", "replicates": 2000,
                      "alpha": 0.05},
    }
    save("e1_main", payload)

    hdr = (f"{'policy':16s}{'exact rate (95% CI)':>26s}"
           f"{'mean gap $ (95% CI)':>28s}{'pass^5':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        e = r["ci"]["exact_rate"]
        m = r["ci"]["mean_excess"]
        exact = f"{e['point']:.3f} [{e['low']:.3f}, {e['high']:.3f}]"
        gap = f"{m['point']/100:.2f} [{m['low']/100:.2f}, {m['high']/100:.2f}]"
        print(f"{r['policy']:16s}{exact:>26s}{gap:>28s}{r['pass_at_k']:9.1%}")

    print("\n  mean-gap difference from the finality gate, shared task resample:")
    for name, d in sorted(comparisons.items(), key=lambda kv: kv[1]["point"]):
        crosses = "" if (d["low"] < 0) == (d["high"] < 0) else "   (interval spans 0)"
        print(f"    gate - {name:14s} ${d['point']/100:8.2f} "
              f"[{d['low']/100:8.2f}, {d['high']/100:8.2f}]{crosses}")


if __name__ == "__main__":
    main()
