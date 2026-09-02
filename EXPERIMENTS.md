# Experiment log

Every iteration, including the ones that came back wrong. Configurations, what
the numbers said, what was diagnosed, and what changed. The corpus fingerprint
for the published results is `35c002b563fc9c8f`; every `results/*.json` carries
its own fingerprint, seeds and git revision.

Standing configuration unless stated: 321 tasks, 9 archetypes, evaluation seeds
`(0,1,2,3,4)`, fault intensity 0.30, step budget 40.

---

## Round 1 — the environment does not discriminate

**Ran.** Nine archetypes, one case each, no faults, eight policies.

**Result.** `rule_based`, `react`, `reflection` and `transactional` all scored
identically at −$43 or −$18. Every one of them escalated on every task.

**Diagnosis.** Not a benchmark property. The polling policies read a system,
called `wait`, and then re-decided from the *same* read — `_last(obs, tool)`
returns the most recent result however old it is. They waited past the
determination instant and escalated without ever looking again.

**Change.** Added `Policy._fresh`, which returns `None` if a `wait` has occurred
since the read. Polling policies use it; the docstring records why. After the
fix a proper gradient appeared: eager 11.8% → majority 35.2% → ReAct 49.2% →
finality gate 86.3%.

---

## Round 2 — two design flaws in the economics

**Observed.** On `unresolvable` tasks the reference (escalating) scored −$43
while a policy that simply closed scored −$25. The reference was worse than
doing nothing. Separately, nothing stopped a policy waiting past the ship-by
deadline and shipping anyway.

**Diagnosis.** Escalation cost $18 and prevented nothing — the money still
settled and nobody shipped. And the deadline was decorative.

**Change.** (a) Shipping after the ship-by date now fails: the customer has
cancelled. (b) Escalation hands to an analyst who picks the case up 200 ticks
after the deadline and completes the disposition of money already held, without
starting new money movement. Both are recorded in ASSUMPTIONS.md as choices.

---

## Round 3 — every task got the same faults

**Ran.** Full corpus, 8 policies, seed 0.

**Result.** `rule_based`, `react`, `reflection` at exactly 0.0% with 100%
escalation; `eager` and `majority` numerically identical to each other.

**Diagnosis.** `evaluate()` passed `seed=0` to every task, and `Environment`
used it *in place of* the case's own schedule seed. Because every case's log has
the same four-event shape, seeding the fault engine with the same number gave
all 321 tasks an identical fault pattern — the same delivery lost in every one.
This looked like a policy bug for some time.

**Change.** `world.schedule_seed_for(case_seed, eval_seed)` mixes the two. The
docstring records the failure so it is not reintroduced.

---

## Round 4 — the twin pairs did not hold, three times

**Target.** Every twin pair indistinguishable at the decision instant under all
five evaluation seeds.

| attempt | valid pairs | discarded | mean reseeds | cause found |
|---|---:|---:|---:|---|
| initial (1 seed) | 48 | 0 | 4.23 | — |
| across 5 seeds | **1** | 44 | 47.0 | reorder unbounded in time |
| + bounded reorder | 20 | 25 | 25.9 | reorder consumed shared RNG |
| + identity-keyed reorder | 23 | 22 | 27.5 | still diverging |
| + duplicate offsets pre-drawn, canonical comparison | **45** | **0** | **1.00** | — |

**Diagnoses, in order.**

1. `REORDER` swapped delivery timestamps with no bound, so a terminal delivery
   could arrive 450 ticks before it was sent — revealing the hidden outcome
   before the decision instant. Bounded to a 60-tick window, which is what a
   queue's in-flight window actually is.
2. The reorder pass drew from the shared sequential generator once per adjacent
   delivery pair. The two members of a pair have different numbers of deliveries
   — a settlement is broadcast to four systems, a failure to one — so the streams
   desynchronised and the *early* deliveries got reordered differently. Replaced
   with a draw keyed on the two deliveries' identities.
3. Duplicate offsets were drawn *inside* the emission loop, which runs only for
   subscribed events, reintroducing the same desynchronisation one level down and
   giving the two members different stale-read lags. Pre-drawn in the fixed
   prelude.
4. The comparison itself was wrong. Diffing a failing pair showed the views were
   identical except for the task id embedded in the capture reference
   (`Xa-cap1` vs `Xb-cap1`) — the pre-decision deliveries matched exactly. The
   property wanted is indistinguishability *up to renaming of the case*.

**Outcome.** 45 pairs, zero discarded, one attempt each. The construction is
sound by design rather than by search, and E3 re-verifies all 45 independently.

---

## Round 5 — policies that could not win, and one that was a no-op

**Observed.** `pending_fail` sat at 0% for every polling policy. `reflection`
produced numbers identical to `react` to the cent.

**Diagnoses.** (a) The fault schedule is built once from the case's canonical
log, so an agent-initiated retry settled in the world and was *never delivered
to any system*. A successful retry was invisible to the policy that made it.
(b) Every naive policy re-submitted the same capture on every turn — up to 40
charges — because nothing recorded that a retry had gone out. (c) Reflection
re-read the same replica in the same instant, which returns the same answer.

**Changes.** (a) `Environment._deliver_new` schedules agent-created events under
the same fault profile. (b) Single-retry discipline: `eager` fires and forgets,
the others retry once and follow up. (c) Reflection now lets the clock move
before committing, which is what a second look means operationally.

**Effect.** `pending_fail` went from 0% to 19%/16%/12% for the three polling
policies.

---

## Round 6 — a fault family that was never implemented

**Ran.** E2, all seven families, `only:` and `without:` arms.

**Result.** `only:late_reversal` was identical to the no-fault baseline and
`without:late_reversal` identical to the full profile, to the cent.

**Diagnosis.** Measured firing rates directly: delay 1.52/episode, duplicate
1.49, loss 2.26, reorder 0.68, partial_commit 0.17, stale_read 1.22, and
**late_reversal 0.000**. It was declared in `FAULT_FAMILIES` and implemented
nowhere in the profile path. It is a world fault, not a delivery fault.

**Change.** Split `PROFILE_FAMILIES` (six) from `FAULT_FAMILIES` (seven). Late
reversal is carried by the `late_chargeback` archetype and ablated by removing
that archetype, which E2 now does separately. Firing rates are reported in the
paper so a flat ablation row can be told from an unimplemented one.

**Kept as a finding.** `duplicate` and `reorder` fire often and change no
policy's decision. Duplicates visibly corrupt the ledger or bank feed in 49% of
episodes without altering a decision made from processor status. That is a
result about where those faults hurt, and it is reported rather than tuned away.

---

## Round 7 — a metric nothing exercised

**Observed.** `premature` was 0.0% for every policy except `random`.

**Diagnosis.** No plausible policy in the set ever shipped before determination.
The metric was correct and idle.

**Change.** Added `OptimisticPolicy`, which ships as soon as the ledger shows a
clearing balance — posted the moment a capture is *submitted*. This is a real
merchant pattern, not a strawman.

**Effect.** It became the most interesting row in the paper: 65.7% exact
(second-best), 66.0% premature, and the worst paired loss in the suite.

---

## Round 8 — the reference was not optimal

**Ran.** E6: 1,215 plans per task (wait × retry-key × wait × terminal) on a
40-task sample, comparing every plan's terminal position against the reference.

**Result.** The reference was beaten on 8 of 40 tasks: 5 `unresolvable`, 1
`pending_fail`, 2 `late_chargeback`.

**Diagnosis.** Six were genuine defects. On unresolvable cases whose capture
will settle, the reference refunded when it should have shipped *before* the
deadline — the goods can go out now and the money lands later. On a recoverable
failure it waited for a failure it already knew was coming instead of submitting
the replacement immediately.

**Change.** The reference now acts on what it knows: ship when the capture will
settle; retry immediately under a fresh key when it will fail recoverably, since
a fresh key carries no double-charge risk precisely because the original never
settles.

**Re-ran.** Beaten on **2 of 40**, both `late_chargeback` — the documented case
where an unforeseeable fact punishes a correct decision.

**Side effect, reported not hidden.** The corrected reference ships before
determination on 86% of tasks, and every policy's excess loss rose because the
bound got tighter. The finality gate went from $4.41 to $31.37 mean, almost all
of it on `unresolvable` ($245.16/case). That number is now the paper's estimate
of what finality information is worth.

---

## Final runs

| experiment | what it establishes | headline |
|---|---|---|
| E1 main | policy comparison, 14,445 graded episodes | gate 85.4% exact / $31.37 mean |
| E2 ablation | fault attribution + firing rates | loss dominates; gate invariant across all arms |
| E3 paired | 45/45 pairs verified; accuracy vs paired ranking | 6 rank inversions |
| E4 transfer | tuned on public, measured on regenerated | tuned gap $37.48 vs $3.85 control floor |
| E5 costs | 45 cost configurations | full order stable in 15/45; gate leads in 45/45 |
| E6 oracle | exhaustive plan search | reference beaten only on 2 chargeback tasks |

**Reproduction.** `make reproduce` runs all of it from a clean tree: corpus,
35 tests, six experiments, three figures, five tables, and the PDF. The paper
compiles with zero undefined references and no hand-entered numbers.
