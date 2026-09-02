"""E3 -- what the paired counterfactuals reveal that aggregates hide.

Each pair is two tasks with identical observations at the decision instant and
opposite correct actions.  A policy that commits without establishing finality
scores well on the member whose capture settles and badly on the member whose
capture fails; averaging inside the pair prices the gamble instead of rewarding
it.  The experiment reports both halves separately so the effect is visible,
and re-checks the indistinguishability property on the corpus it is using
rather than trusting the builder.
"""

from __future__ import annotations

from _common import banner, provenance, save

from finalitybench.faults import FaultProfile
from finalitybench.policies import default_policies
from finalitybench.runner import evaluate, summarize
from finalitybench.tasks import build_corpus, observations_match
from finalitybench.world import EVAL_SEEDS


def main() -> None:
    banner("E3 paired counterfactuals")
    corpus = build_corpus(n_tasks=320)
    profile = FaultProfile()
    pairs = corpus.twin_pairs

    verified = sum(1 for a, b in pairs if observations_match(a, b, profile, EVAL_SEEDS))
    print(f"  {verified}/{len(pairs)} pairs verified indistinguishable across "
          f"{len(EVAL_SEEDS)} seeds")

    grades = evaluate(default_policies(), corpus, profile=profile, seeds=EVAL_SEEDS)
    index = {(g.policy, g.task_id, g.seed): g for g in grades}

    rows = []
    for policy in default_policies():
        settle, fail, n = 0, 0, 0
        premature_pairs = 0
        for a, b in pairs:
            for seed in EVAL_SEEDS:
                ga = index.get((policy.name, a.task_id, seed))
                gb = index.get((policy.name, b.task_id, seed))
                if ga is None or gb is None:
                    continue
                settle += ga.excess_loss
                fail += gb.excess_loss
                n += 1
                if ga.premature or gb.premature:
                    premature_pairs += 1
        overall = summarize(grades, policy.name)
        rows.append({
            "policy": policy.name,
            "n_pair_runs": n,
            "settle_twin_mean": settle / n,
            "fail_twin_mean": fail / n,
            "pair_mean": (settle + fail) / (2 * n),
            "spread": abs(settle - fail) / n,
            "premature_pair_rate": premature_pairs / n,
            "corpus_exact_rate": overall.exact_rate,
            "corpus_mean_excess": overall.mean_excess,
        })

    # The claim worth stating precisely: ranking by single-task accuracy and
    # ranking by pair-mean loss are not the same ranking.
    by_accuracy = [r["policy"] for r in sorted(rows, key=lambda r: -r["corpus_exact_rate"])]
    by_pair = [r["policy"] for r in sorted(rows, key=lambda r: r["pair_mean"])]
    inversions = sum(
        1
        for i, p in enumerate(by_accuracy)
        for q in by_accuracy[i + 1:]
        if by_pair.index(p) > by_pair.index(q)
    )

    save("e3_paired", {
        "provenance": provenance(experiment="e3_paired"),
        "corpus": corpus.stats(),
        "seeds": list(EVAL_SEEDS),
        "n_pairs": len(pairs),
        "pairs_verified": verified,
        "rank_by_accuracy": by_accuracy,
        "rank_by_pair_mean": by_pair,
        "rank_inversions": inversions,
        "rows": rows,
    })

    print(f"{'policy':16s}{'settle$':>10s}{'fail$':>10s}{'pair$':>10s}{'prem-pair':>11s}")
    for r in rows:
        print(f"{r['policy']:16s}{r['settle_twin_mean']/100:10.2f}"
              f"{r['fail_twin_mean']/100:10.2f}{r['pair_mean']/100:10.2f}"
              f"{r['premature_pair_rate']:11.1%}")
    print(f"  rank inversions between the two orderings: {inversions}")


if __name__ == "__main__":
    main()
