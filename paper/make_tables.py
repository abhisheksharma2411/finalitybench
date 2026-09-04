"""Generate every LaTeX table and numeric macro from results/.

Nothing in the paper is a typed-in number.  Each table is written to
``paper/tables/`` and each figure in the prose refers to a macro defined in
``paper/numbers.tex``, so a re-run of the experiments updates the paper.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "paper" / "tables"

LABEL = {
    "random": "random", "optimistic": "optimistic ship", "eager": "eager",
    "majority": "majority vote", "rule_based": "rule-based SOP",
    "react": "ReAct loop", "reflection": "reflection",
    "transactional": "finality gate", "oracle": "finality oracle (reference)",
}
ORDER = ["random", "eager", "majority", "optimistic", "rule_based",
         "reflection", "react", "transactional", "oracle"]


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def money(cents, places=2):
    return f"{cents/100:,.{places}f}"


def pct(x, places=1):
    return f"{x*100:.{places}f}"


def _ci(entry, scale=1.0, places=1):
    return (f"{entry['point']*scale:.{places}f} "
            f"[{entry['low']*scale:.{places}f}, {entry['high']*scale:.{places}f}]")


def table_main(d):
    rows = {r["policy"]: r for r in d["policies"]}
    k = len(d["seeds"])
    out = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{exact (\%)} & \multicolumn{3}{c}{position gap (\$)}"
        r" & \multicolumn{2}{c}{effects (\%)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
        rf"policy & single run & pass\textsuperscript{{{k}}} & mean & p95 & max"
        r" & pre-det.\ irrev. & duplicate \\",
        r"\midrule",
    ]
    for name in ORDER:
        r = rows[name]
        bold = r"\bfseries " if name == "transactional" else ""
        ci = r.get("ci", {})
        exact = (_ci(ci["exact_rate"], 100, 1) if "exact_rate" in ci
                 else pct(r["exact_rate"]))
        gap = (_ci(ci["mean_excess"], 0.01, 2) if "mean_excess" in ci
               else money(r["mean_excess"]))
        out.append(
            f"{bold}{LABEL[name]} & {exact} & {pct(r['pass_at_k'])} & "
            f"{gap} & {money(r['p95_excess'])} & "
            f"{money(r['max_excess'])} & {pct(r['premature_rate'])} & "
            f"{pct(r['duplicate_rate'])} \\\\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table_archetype(d):
    rows = {r["policy"]: r for r in d["policies"]}
    archs = sorted(rows["oracle"]["by_archetype"])
    # Rotated headers eat horizontal space proportional to their length, so the
    # archetype names are abbreviated here and spelled out in the caption.
    short = {
        "duplicate_settlement": "duplicate",
        "late_chargeback": "late chargeback",
        "lost_settlement": "lost settlement",
        "partial_ledger": "partial ledger",
        "pending_fail": "pending fail",
        "pending_fail_hard": "fail, no retry",
        "pending_settle": "pending settle",
        "stale_processor": "stale replica",
        "unresolvable": "unresolvable",
    }
    out = [r"\begin{tabular}{l" + "r" * len(archs) + "}", r"\toprule",
           "policy & " + " & ".join(
               rf"\rotatebox{{55}}{{\small {short.get(a, a)}}}" for a in archs)
           + r" \\", r"\midrule"]
    for name in ORDER:
        cells = [pct(rows[name]["by_archetype"][a]["exact_rate"], 0) for a in archs]
        out.append(f"{LABEL[name]} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table_paired(d):
    rows = {r["policy"]: r for r in d["rows"]}
    out = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"policy & settles (\$) & fails (\$) & pair (\$) & prem.\ (\%) \\",
           r"\midrule"]
    for name in ORDER:
        r = rows[name]
        out.append(
            f"{LABEL[name]} & {money(r['settle_twin_mean'])} & "
            f"{money(r['fail_twin_mean'])} & {money(r['pair_mean'])} & "
            f"{pct(r['premature_pair_rate'])} \\\\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table_ablation(d):
    arms = {a["label"]: a for a in d["arms"]}
    families = d["families"]
    shown = ["majority", "rule_based", "react", "transactional"]
    out = [r"\begin{tabular}{l" + "r" * (len(shown) * 2) + "}", r"\toprule",
           "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{LABEL[p]}}}" for p in shown) + r" \\"]
    out.append("".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(shown))))
    out.append("fault family & " + " & ".join("only & minus" for _ in shown) + r" \\")
    out.append(r"\midrule")
    none = {p: arms["none"]["policies"][p]["mean_excess"] for p in shown}
    every = {p: arms["all"]["policies"][p]["mean_excess"] for p in shown}
    out.append("none (baseline) & " + " & ".join(f"{money(none[p])} & ---" for p in shown) + r" \\")
    for f in families:
        cells = []
        for p in shown:
            only = arms[f"only:{f}"]["policies"][p]["mean_excess"] - none[p]
            without = every[p] - arms[f"without:{f}"]["policies"][p]["mean_excess"]
            cells.append(f"{money(only)} & {money(without)}")
        rate = d["firing_rates"][f]
        out.append(f"{f.replace('_', ' ')} ({rate:.2f}/ep) & " + " & ".join(cells) + r" \\")
    out.append(r"\midrule")
    out.append("all six & " + " & ".join(f"{money(every[p])} & ---" for p in shown) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table_transfer(d):
    out = [r"\begin{tabular}{llrrr}", r"\toprule",
           r"configuration & knobs & public (\$) & hidden (\$) & gap (\$) \\",
           r"\midrule"]
    for r in d["rows"]:
        out.append(
            f"rule-based, {r['config']} & $({r['poll_interval']},{r['max_polls']})$ & "
            f"{money(r['public_mean_excess'])} & {money(r['hidden_mean_excess'])} & "
            f"{money(r['transfer_gap'])} \\\\"
        )
    for r in d["control"]:
        out.append(
            f"finality gate (control) & --- & {money(r['public_mean_excess'])} & "
            f"{money(r['hidden_mean_excess'])} & {money(r['transfer_gap'])} \\\\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def _interaction_macros(e2):
    """The loss-by-delay two-by-two, for the rule-based procedure."""
    rows = [r for r in e2.get("interactions", [])
            if {r["a"], r["b"]} == {"loss", "delay"} and r["policy"] == "rule_based"]
    if not rows:
        return {}
    r = rows[0]
    loss = r["effect_b"] if r["b"] == "loss" else r["effect_a"]
    delay = r["effect_a"] if r["b"] == "loss" else r["effect_b"]
    return {
        "lossAlone": money(loss),
        "delayAlone": money(delay),
        "lossDelayBoth": money(r["effect_ab"]),
        "lossDelayInter": money(abs(r["interaction"])),
    }


def model_context(e7):
    """The finality gate restricted to the episodes the models actually ran.

    Comparing a model's score on a subset against the gate's score on the full
    corpus would compare two different task sets. The gate's numbers here are
    computed on exactly the episodes the models attempted.
    """
    ok = [r for r in e7["rows"] if r["ok"]]
    keys = {(r["task_id"], r["seed"]) for r in ok}
    gaps = [e7["gate_gap"][f"{t}|{s}"] for t, s in keys]
    if not gaps:
        return {"exact": 0.0, "mean": 0.0, "n": 0}
    return {"exact": sum(1 for g in gaps if g == 0) / len(gaps),
            "mean": sum(gaps) / len(gaps), "n": len(gaps)}


def table_models(e7):
    """Language models, by tier."""
    rows = e7["rows"]
    ctx = model_context(e7)
    out = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
           r"system & tier & episodes & failed & exact (\%) & mean gap (\$)"
           r" & pre-det.\ (\%) & steps \\",
           r"\midrule",
           rf"finality gate & policy & {ctx['n']} & 0 & {pct(ctx['exact'],1)} & "
           rf"{money(ctx['mean'])} & 0.0 & --- \\",
           r"\midrule"]
    for entry in e7["models"]:
        name = entry["name"]
        mine = [r for r in rows if r["model"] == name]
        ok = [r for r in mine if r["ok"]]
        proto = sum(1 for r in mine if not r["ok"])
        # A rate computed from one or two episodes that slipped past a rate
        # limit is noise wearing a percent sign. Below the threshold the row
        # records what happened and reports no statistics.
        if len(ok) < 10:
            out.append(f"\\texttt{{{name}}} & {entry['tier']} & {len(ok)} & {proto} & "
                       f"\\multicolumn{{4}}{{c}}{{\\emph{{rate-limited, not evaluated}}}} \\\\")
            continue
        exact = sum(1 for r in ok if r["exact"]) / len(ok)
        gap = sum(r["gap"] for r in ok) / len(ok)
        prem = sum(1 for r in ok if r["premature"]) / len(ok)
        steps = sum(r["steps"] for r in ok) / len(ok)
        out.append(
            f"\\texttt{{{name}}} & {entry['tier']} & {len(ok)} & {proto} & "
            f"{pct(exact,1)} & {money(gap)} & {pct(prem,1)} & {steps:.1f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def model_macros(e7):
    rows = [r for r in e7["rows"] if r["ok"]]
    if not rows:
        return {}
    best = None
    for entry in e7["models"]:
        mine = [r for r in rows if r["model"] == entry["name"]]
        if not mine:
            continue
        exact = sum(1 for r in mine if r["exact"]) / len(mine)
        if best is None or exact > best[1]:
            best = (entry["name"], exact, sum(r["gap"] for r in mine) / len(mine))
    total = len(e7["rows"])
    proto = sum(1 for r in e7["rows"] if r.get("protocol_error"))
    ctx = model_context(e7)
    # A model counts as evaluated only with a usable sample. One episode that
    # slipped through a rate limit is not an evaluation.
    MIN_EPISODES = 10
    ran = [e["name"] for e in e7["models"]
           if sum(1 for r in e7["rows"] if r["model"] == e["name"] and r["ok"])
           >= MIN_EPISODES]
    blocked = [e["name"] for e in e7["models"] if e["name"] not in ran]
    return {
        "nModelsRan": len(ran),
        "nModelsBlocked": len(blocked),
        "blockedModels": ", ".join(f"\\texttt{{{b}}}" for b in blocked) or "none",
        "modelSubsetEpisodes": ctx["n"],
        "gateOnSubsetExact": pct(ctx["exact"], 1),
        "gateOnSubsetGap": money(ctx["mean"]),
        "nModels": len(e7["models"]),
        "nModelEpisodes": total,
        "modelProtocolRate": pct(proto / max(1, total), 1),
        "bestModel": best[0].replace("_", r"\_") if best else "n/a",
        "bestModelExact": pct(best[1], 1) if best else "0",
        "bestModelGap": money(best[2]) if best else "0",
        "modelPremature": pct(
            sum(1 for r in rows if r["premature"]) / max(1, len(rows)), 1),
        "modelProbeRate": pct(
            sum(1 for r in rows if "probe_processor" in r["tools"]) / max(1, len(rows)), 1),
        "modelWaitRate": pct(
            sum(1 for r in rows if "wait" in r["tools"]) / max(1, len(rows)), 1),
    }


def macros(e1, e2, e3, e4, e5, e6):
    rows = {r["policy"]: r for r in e1["policies"]}
    corpus = e1["corpus"]
    gate, opt = rows["transactional"], rows["optimistic"]
    unresolvable = gate["by_archetype"]["unresolvable"]["mean_excess"]
    defs = {
        "nTasks": corpus["n_tasks"],
        "nPairs": corpus["n_pairs"],
        "nPairTasks": corpus["n_pairs"] * 2,
        "nSeeds": len(e1["seeds"]),
        "nGrades": f"{e1['n_grades']:,}",
        "nArchetypes": len(corpus["archetype_counts"]),
        "corpusFingerprint": corpus["fingerprint"],
        "pairReseed": f"{corpus['pair_reseed_mean']:.2f}",
        "pairsVerified": e3["pairs_verified"],
        "faultIntensity": f"{e1['profile']['intensity']:.2f}",
        "gateExact": pct(gate["exact_rate"]),
        "gatePassK": pct(gate["pass_at_k"]),
        "gateMean": money(gate["mean_excess"]),
        "gateUnresolvable": money(unresolvable),
        "optExact": pct(opt["exact_rate"]),
        "optPassK": pct(opt["pass_at_k"]),
        "optPremature": pct(opt["premature_rate"]),
        "optSettleTwin": money(
            next(r for r in e3["rows"] if r["policy"] == "optimistic")["settle_twin_mean"]),
        "optFailTwin": money(
            next(r for r in e3["rows"] if r["policy"] == "optimistic")["fail_twin_mean"]),
        "optPairMean": money(
            next(r for r in e3["rows"] if r["policy"] == "optimistic")["pair_mean"]),
        "gatePairMean": money(
            next(r for r in e3["rows"] if r["policy"] == "transactional")["pair_mean"]),
        "reactExact": pct(rows["react"]["exact_rate"]),
        "reactPassK": pct(rows["react"]["pass_at_k"]),
        "ruleExact": pct(rows["rule_based"]["exact_rate"]),
        "rulePassK": pct(rows["rule_based"]["pass_at_k"]),
        "rankInversions": e3["rank_inversions"],
        "gateExactCI": _ci(
            next(r for r in e1["policies"] if r["policy"] == "transactional")
            ["ci"]["exact_rate"], 100, 1),
        "gateGapCI": _ci(
            next(r for r in e1["policies"] if r["policy"] == "transactional")
            ["ci"]["mean_excess"], 0.01, 2),
        "gateVsReact": (lambda d: f"{d['point']/100:.2f} "
                        f"[{d['low']/100:.2f}, {d['high']/100:.2f}]")(
            e1["gate_vs_others_mean_gap"]["react"]),
        "bootReplicates": e1["bootstrap"]["replicates"],
        "bootUnits": next(r for r in e1["policies"]
                          if r["policy"] == "transactional")["ci"]["exact_rate"]["n_units"],
        "tunedGap": money(e4["rows"][0]["transfer_gap"]),
        "controlGap": money(e4["control"][0]["transfer_gap"]),
        "tunedPublic": money(e4["rows"][0]["public_mean_excess"]),
        "tunedHidden": money(e4["rows"][0]["hidden_mean_excess"]),
        "costConfigs": e5["n_configurations"],
        "costStable": e5["identical_ranking"],
        "costGateAhead": e5["gate_ahead_of_all_ungated"],
        "planSearchSize": f"{e6['plans_per_task']:,}",
        "planSearchTasks": e6["tasks_checked"],
        "planSearchBeaten": e6["tasks_where_reference_beaten"],
        "oraclePremature": pct(rows["oracle"]["premature_rate"]),
        "lossFiring": f"{e2['firing_rates']['loss']:.2f}",
        "dupFiring": f"{e2['firing_rates']['duplicate']:.2f}",
        "reorderFiring": f"{e2['firing_rates']['reorder']:.2f}",
        "dupMajority": money(
            next(a for a in e2["arms"] if a["label"] == "only:duplicate")
            ["policies"]["majority"]["mean_excess"]
            - next(a for a in e2["arms"] if a["label"] == "none")
            ["policies"]["majority"]["mean_excess"]),
        **_interaction_macros(e2),
    }
    lines = [r"% Generated by paper/make_tables.py -- do not edit."]
    for key, value in defs.items():
        lines.append(rf"\newcommand{{\{key}}}{{{value}}}")
    return "\n".join(lines)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    e1, e2, e3 = load("e1_main"), load("e2_ablation"), load("e3_paired")
    e4, e5, e6 = load("e4_contamination"), load("e5_costs"), load("e6_oracle")

    (TABLES / "main.tex").write_text(table_main(e1))
    (TABLES / "archetype.tex").write_text(table_archetype(e1))
    (TABLES / "paired.tex").write_text(table_paired(e3))
    (TABLES / "ablation.tex").write_text(table_ablation(e2))
    (TABLES / "transfer.tex").write_text(table_transfer(e4))
    e7_path = RESULTS / "e7_models.json"
    extra = {}
    if e7_path.exists():
        e7 = load("e7_models")
        (TABLES / "models.tex").write_text(table_models(e7))
        extra = model_macros(e7)
    text = macros(e1, e2, e3, e4, e5, e6)
    if extra:
        text += "\n" + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in extra.items())
    (ROOT / "paper" / "numbers.tex").write_text(text + "\n")
    for f in sorted(TABLES.glob("*.tex")):
        print(f"  {f.relative_to(ROOT)}")
    print(f"  paper/numbers.tex")


if __name__ == "__main__":
    main()
