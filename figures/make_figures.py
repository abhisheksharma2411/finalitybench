"""Regenerate every figure from results/.  No number is typed in here."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"

INK = "#1b1b1b"
ACCENT = "#b3411b"
MUTED = "#8a8a8a"
GATE = "#1f5f8b"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

ORDER = ["eager", "random", "majority", "rule_based", "reflection", "react",
         "optimistic", "transactional", "oracle"]
LABEL = {
    "eager": "eager", "random": "random", "majority": "majority vote",
    "rule_based": "rule-based SOP", "reflection": "reflection", "react": "ReAct loop",
    "optimistic": "optimistic ship", "transactional": "finality gate",
    "oracle": "finality oracle",
}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def fig1_policies():
    """Accuracy against reliability: single-shot exactness versus pass^5."""
    d = load("e1_main")
    rows = {r["policy"]: r for r in d["policies"]}
    names = [n for n in ORDER if n in rows]
    exact = [rows[n]["exact_rate"] * 100 for n in names]
    passk = [rows[n]["pass_at_k"] * 100 for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), width_ratios=[1.15, 1])
    y = range(len(names))
    ax1.barh([i + 0.2 for i in y], exact, height=0.38, color=MUTED, label="any single seed")
    ax1.barh([i - 0.2 for i in y], passk, height=0.38, color=ACCENT, label=f"all {len(d['seeds'])} seeds")
    ax1.set_yticks(list(y), [LABEL[n] for n in names])
    ax1.invert_yaxis()
    ax1.set_xlabel("tasks scored exactly right (%)")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.5,
               bbox_to_anchor=(1.0, -0.02))
    ax1.set_xlim(0, 108)
    ax1.set_title("Being right once is not being reliable", loc="left", fontsize=9)

    mean = [rows[n]["mean_excess"] / 100 for n in names]
    pair = [rows[n]["paired"]["mean_pair_excess"] / 100 for n in names]
    ax2.scatter(mean, pair, s=26, color=[GATE if n == "transactional" else
                                         (ACCENT if n == "optimistic" else INK) for n in names])
    # ReAct and reflection land on top of each other; nudge one label off.
    offsets = {n: (4, 3) for n in names}
    offsets["reflection"] = (4, -9)
    offsets["transactional"] = (-8, 8)
    for n, x, yy in zip(names, mean, pair):
        ax2.annotate(LABEL[n], (x, yy), textcoords="offset points",
                     xytext=offsets[n], fontsize=7,
                     color=GATE if n == "transactional" else
                     (ACCENT if n == "optimistic" else INK))
    lim = max(max(mean), max(pair)) * 1.12
    ax2.plot([0, lim], [0, lim], lw=0.7, ls=":", color=MUTED)
    ax2.set_xlim(-12, lim)
    ax2.set_ylim(-12, lim)
    ax2.set_xlabel("mean excess loss, all tasks ($)")
    ax2.set_ylabel("mean excess loss, paired ($)")
    ax2.set_title("Pairs price the gamble", loc="left", fontsize=9)

    fig.savefig(OUT / "fig1_policies.pdf")
    plt.close(fig)
    print("  fig1_policies.pdf")


def fig2_ablation():
    """What each fault family costs, isolated and removed."""
    d = load("e2_ablation")
    arms = {a["label"]: a for a in d["arms"]}
    families = d["families"]
    shown = ["react", "rule_based", "majority"]
    none = {p: arms["none"]["policies"][p]["mean_excess"] / 100 for p in shown}
    every = {p: arms["all"]["policies"][p]["mean_excess"] / 100 for p in shown}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    x = range(len(families))
    width = 0.26
    for i, policy in enumerate(shown):
        only = [arms[f"only:{f}"]["policies"][policy]["mean_excess"] / 100 - none[policy]
                for f in families]
        without = [every[policy] - arms[f"without:{f}"]["policies"][policy]["mean_excess"] / 100
                   for f in families]
        ax1.bar([v + (i - 1) * width for v in x], only, width,
                label=LABEL[policy], color=[INK, ACCENT, MUTED][i])
        ax2.bar([v + (i - 1) * width for v in x], without, width, color=[INK, ACCENT, MUTED][i])

    for ax, title in ((ax1, "added by the family alone"), (ax2, "recovered by removing it")):
        ax.set_xticks(list(x), [f.replace("_", "\n") for f in families], fontsize=7)
        ax.axhline(0, lw=0.6, color=INK)
        ax.set_title(title, loc="left", fontsize=9)
    ax1.set_ylabel("change in mean excess loss ($)")
    ax1.legend(frameon=False, fontsize=7.5)
    fig.suptitle("Loss is dominated by dropped messages, not by duplicated ones",
                 x=0.012, ha="left", fontsize=9.5)
    fig.savefig(OUT / "fig2_ablation.pdf")
    plt.close(fig)
    print("  fig2_ablation.pdf")


def fig3_paired():
    """The two halves of each pair, which aggregate scoring adds together."""
    d = load("e3_paired")
    rows = {r["policy"]: r for r in d["rows"]}
    names = [n for n in ORDER if n in rows and n != "oracle"]
    settle = [rows[n]["settle_twin_mean"] / 100 for n in names]
    fail = [rows[n]["fail_twin_mean"] / 100 for n in names]

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    y = range(len(names))
    ax.barh([i + 0.19 for i in y], settle, height=0.36, color=GATE,
            label="twin whose capture settles")
    ax.barh([i - 0.19 for i in y], fail, height=0.36, color=ACCENT,
            label="twin whose capture fails")
    for i, n in enumerate(names):
        ax.text(max(settle[i], fail[i]) + 6, i, f"pair mean ${rows[n]['pair_mean']/100:,.0f}",
                va="center", fontsize=7, color=INK)
    ax.set_yticks(list(y), [LABEL[n] for n in names])
    ax.invert_yaxis()
    ax.axvline(0, lw=0.6, color=INK)
    ax.set_xlabel("mean excess loss ($)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title(
        f"Identical observations, opposite correct actions "
        f"({d['pairs_verified']}/{d['n_pairs']} pairs verified)",
        loc="left", fontsize=9)
    fig.savefig(OUT / "fig3_paired.pdf")
    plt.close(fig)
    print("  fig3_paired.pdf")


def main():
    OUT.mkdir(exist_ok=True)
    fig1_policies()
    fig2_ablation()
    fig3_paired()


if __name__ == "__main__":
    main()
