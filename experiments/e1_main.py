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

    rows = []
    for policy in policies:
        s = summarize(grades, policy.name)
        rows.append({
            **s.as_dict(),
            "pass_at_k": pass_at_k(grades, policy.name, len(EVAL_SEEDS)),
            "paired": paired_excess(grades, corpus, policy.name),
            "by_archetype": by_archetype(grades, policy.name),
        })

    payload = {
        "provenance": provenance(experiment="e1_main"),
        "corpus": corpus.stats(),
        "profile": {"label": profile.label(), "intensity": profile.intensity},
        "seeds": list(EVAL_SEEDS),
        "n_grades": len(grades),
        "store": store.info().as_dict(),
        "policies": rows,
    }
    save("e1_main", payload)

    hdr = f"{'policy':16s}{'exact':>8s}{'pass^5':>8s}{'mean$':>10s}{'p95$':>10s}{'max$':>10s}{'prem':>7s}{'dup':>7s}{'pair$':>10s}"
    print(hdr)
    for r in rows:
        print(f"{r['policy']:16s}{r['exact_rate']:8.1%}{r['pass_at_k']:8.1%}"
              f"{r['mean_excess']/100:10.2f}{r['p95_excess']/100:10.2f}"
              f"{r['max_excess']/100:10.2f}{r['premature_rate']:7.1%}"
              f"{r['duplicate_rate']:7.1%}{r['paired']['mean_pair_excess']/100:10.2f}")


if __name__ == "__main__":
    main()
