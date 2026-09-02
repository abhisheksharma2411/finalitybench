# Novelty

What is new here, what is not, and against which prior work. Every paper listed
was fetched and checked — title, authors, date — rather than recalled.

## The claim

We are not aware of a benchmark that makes **finality** — whether an operation's
outcome has become a fact — the independent variable, and grades agent decisions
on **executed monetary effect** across several financial systems that disagree by
construction.

We deliberately do not claim to be the first financial agent benchmark, the
first reconciliation benchmark, or the first to study payment workflows
formally. Each of those is occupied, and the narrower claim is the one the
evidence supports.

## Against the closest prior work

**ClawArena** (arXiv:2604.04202, Ji et al., Apr 2026) is the nearest in
construction: each scenario maintains a complete hidden ground truth and exposes
only noisy, partial and sometimes contradictory traces. The difference is what
the agent produces. ClawArena grades multiple-choice selection and shell checks —
the agent reports a *belief*. FinalityBench grades money that moved. An agent
here can hold a perfectly correct belief and still lose the cost of goods by
acting on it four hundred ticks too early. ClawArena's hidden truth is a fact
state; ours is an append-only log whose projections diverge under named fault
semantics, which is what makes the fault-family ablation possible at all.

**CFAgentBench** (arXiv:2606.22000, Jun 2026) runs agents against 35 self-hosted
mock applications, grades functional correctness, and includes a money-movement
guard: 278 instances where the correct behaviour is to stage a payment for human
approval, and executing even the correct transaction fails the task. That guard
is a **static policy rule** — the action is forbidden regardless of system state.
Ours is a **temporal condition**: the same action is correct or catastrophic
depending on whether an outcome has become a fact, and the benchmark's job is to
make an agent establish which.

**FinBalance** (arXiv:2606.15949, Tumpati et al., Jun 2026) reconciles
multi-document source bundles into journal entries and a balance sheet against
deterministic ground truth. It is a static corpus; the difficulty is accounting
judgement, not asynchrony. There is no clock and nothing irreversible.

**AsyncTool** (arXiv:2605.27995, Shi et al., May 2026) introduces realistic tool
response latency under concurrent multi-task execution and measures whether
agents use idle time productively. The delay is a *scheduling* cost. In
FinalityBench the delay is *epistemic* — the answer does not exist yet — and it
carries a monetary consequence. AsyncTool has no financial component.

**Agentic Abstention** (arXiv:2606.28733, Luo, Wen and Wang, Jun 2026) treats
abstention as a sequential decision in which an agent may answer, abstain, or
gather more information each turn, over 28,000 tasks and 13 systems, and finds
agents struggle when a task looks feasible until the environment says otherwise.
That is exactly the shape of our `unresolvable` archetype. The difference is
that abstention there is generic and free; here escalation costs $18 and its
alternative costs the order value, so the benchmark prices the choice rather
than scoring it.

**When Agents Commit Too Soon** (arXiv:2606.22936, Mehta, Jun 2026) diagnoses
premature commitment as an *interpretive* failure — settling on one reading of
the evidence and defending it. Our premature action is *temporal*: acting before
the world has decided. The two can co-occur and are not the same failure.

**Verified Tool Calls** (arXiv:2608.02645, Mansoor, Phadke and Rana, Jul 2026)
proposes postcondition verification, verify-before-retry and idempotency keys
for non-atomic tool failures. This is prior work our strongest baseline
*implements* rather than competes with, and we say so. Our addition is the
finality gate — refusing irreversible action until an authoritative probe
returns a terminal status — and E2 separates what that contributes: the gated
policy's excess loss is identical across all six fault-family ablation arms,
which no verify-before-retry mechanism alone would produce.

**Revisable by Design** (arXiv:2604.23283, Zhai, Li and Wang, Apr 2026)
classifies actions as idempotent, reversible, compensable or irreversible and
shows flexibility is bounded by reversibility. Our action space is built on that
taxonomy; we contribute a setting where the boundary is measured in dollars.

**Beyond Task Completion** (arXiv:2603.03116, Cao, Driouich and Thomas, Mar
2026) shows outcome-only scoring conceals procedural violations in 27–78% of
reported successes. Our paired result is a specific, quantified instance:
because settling outcomes outnumber failing ones in any realistic mix, aggregate
accuracy *systematically* rewards a gamble, and we show a policy that is
second-best by accuracy and worst by paired loss.

## A citation the specification named that does not exist

The project specification listed "FinRCA-Bench" as a differentiation target. A
search returned no such benchmark. It is not cited. The nearest real work on
financial causal analysis is FinCARE (arXiv:2510.20221), which diagnoses from
records without intervening, and it is not close enough to this paper's claim to
warrant a citation for its own sake.

## What is genuinely modest

The pairing idea is not new in the abstract — matched counterfactuals are
standard in causal inference and appear in several agent evaluations. What is
new is applying it where the two members are *provably* indistinguishable to
every tool in the environment, verifying that across the whole seed family, and
showing it changes the ranking.

The economic model is a simplification. Four disjoint deduction terms is not how
a merchant's books work; it is enough to make the ordering of outcomes correct
and no more, and the sensitivity sweep says which conclusions survive moving it.
