"""E4 -- does tuning on the public split survive a regenerated one?

The rule-based procedure has two knobs an operations team would fit against
history: how long to wait between polls and how many polls to make.  The
experiment grid-searches them on the public split, then re-measures the winner
on a split drawn from a different master seed by the same generator.

A benchmark whose hidden split is merely held out from the same draw can be
beaten by memorising tasks.  Regenerating it means the only thing that
transfers is whatever the generator makes true of every draw -- which is the
thing worth measuring.
"""

from __future__ import annotations

from _common import banner, provenance, save

from finalitybench.faults import FaultProfile
from finalitybench.policies import (
    FinalityOracle,
    RuleBasedPolicy,
    TransactionalRuntimePolicy,
)
from finalitybench.runner import evaluate, summarize
from finalitybench.tasks import build_splits
from finalitybench.world import EVAL_SEEDS

INTERVALS = (20, 30, 45, 60, 90, 120)
POLLS = (2, 4, 6, 8, 10, 12)


def score(policy, corpus, profile):
    grades = evaluate([policy, FinalityOracle()], corpus, profile=profile, seeds=EVAL_SEEDS)
    return summarize(grades, policy.name)


def main() -> None:
    banner("E4 tuning transfer, public -> regenerated hidden")
    splits = build_splits(n_tasks=320)
    profile = FaultProfile()

    grid = []
    for interval in INTERVALS:
        for polls in POLLS:
            s = score(RuleBasedPolicy(interval, polls), splits["public"], profile)
            grid.append({"poll_interval": interval, "max_polls": polls,
                         "public_mean_excess": s.mean_excess,
                         "public_exact_rate": s.exact_rate})
    grid.sort(key=lambda r: r["public_mean_excess"])
    best = grid[0]
    default = next(r for r in grid if r["poll_interval"] == 60 and r["max_polls"] == 8)
    print(f"  best on public: interval={best['poll_interval']} polls={best['max_polls']} "
          f"mean=${best['public_mean_excess']/100:.2f} (default ${default['public_mean_excess']/100:.2f})")

    tuned = RuleBasedPolicy(best["poll_interval"], best["max_polls"])
    untuned = RuleBasedPolicy()
    rows = []
    for label, policy in [("tuned", tuned), ("default", untuned)]:
        pub = score(policy, splits["public"], profile)
        hid = score(policy, splits["hidden"], profile)
        rows.append({
            "config": label,
            "poll_interval": policy.poll_interval,
            "max_polls": policy.max_polls,
            "public_mean_excess": pub.mean_excess,
            "hidden_mean_excess": hid.mean_excess,
            "public_exact_rate": pub.exact_rate,
            "hidden_exact_rate": hid.exact_rate,
            "transfer_gap": hid.mean_excess - pub.mean_excess,
        })

    # The finality-gated runtime has nothing fitted to the public split, so its
    # gap is the benchmark's own split-to-split noise floor.  Reporting the
    # tuned policy's gap without it would be meaningless.
    control = []
    for label, policy in [("transactional", TransactionalRuntimePolicy())]:
        pub = score(policy, splits["public"], profile)
        hid = score(policy, splits["hidden"], profile)
        control.append({
            "config": label,
            "public_mean_excess": pub.mean_excess,
            "hidden_mean_excess": hid.mean_excess,
            "transfer_gap": hid.mean_excess - pub.mean_excess,
        })

    save("e4_contamination", {
        "provenance": provenance(experiment="e4_contamination"),
        "public": splits["public"].stats(),
        "hidden": splits["hidden"].stats(),
        "seeds": list(EVAL_SEEDS),
        "grid": grid,
        "best": best,
        "rows": rows,
        "control": control,
    })

    for r in rows + control:
        print(f"  {r['config']:14s} public=${r['public_mean_excess']/100:8.2f} "
              f"hidden=${r['hidden_mean_excess']/100:8.2f} gap=${r['transfer_gap']/100:+8.2f}")


if __name__ == "__main__":
    main()
