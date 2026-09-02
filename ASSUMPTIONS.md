# Assumptions

Choices made without asking, with the reasoning. Anything here is a place a
reasonable reader might have chosen differently.

## Domain and lifecycle

1. **One order, one pending capture per task.** Multi-item orders, partial
   captures, split shipments and concurrent exceptions on one customer are
   absent. Each would add failure modes the corpus cannot express; listed as a
   limitation rather than papered over.

2. **The capture lifecycle** — submitted, then exactly one terminal outcome —
   follows the formal model in the companion HoldSpec artifact
   (doi:10.5281/zenodo.22244465). Real providers have richer lifecycles.

3. **A fresh capture succeeds exactly when the card would work**: either the
   original settled (so the card is good) or ground truth says a retry succeeds.
   Nothing consults the agent's intent.

4. **Shipping after the ship-by deadline is impossible.** The customer has
   cancelled. Without this the deadline is decorative and waiting is free.

## Timing and economics

5. **Ticks are seconds.** Decision at t=120, ship-by at t=600, horizon t=1800.
   The 480-tick runway is wide enough that waiting is a real strategy and narrow
   enough that it competes with the deadline.

6. **Cost of goods is 60% of order value; the dispute fee is $25; escalation
   costs $18.** These are defensible round numbers, not estimates of any
   merchant's books. Card networks levy a per-dispute fee in roughly the $25
   range; $18 is about fifteen minutes of a loaded payment-operations analyst.
   `experiments/e5_costs.py` sweeps all three over 45 configurations: the full
   nine-policy ranking is identical in 15 of them, and the finality gate leads
   every ungated policy in 45 of 45. We claim the latter and not the former.

7. **Escalation is not free and the analyst is conservative.** A human picks the
   case up 200 ticks after the ship-by date and completes the disposition of
   money already held — releases goods if they can still go, otherwise returns
   the money — but does not start new money movement. Re-attempting a payment is
   a separate workflow with its own authorisation, not something an exception
   queue does. Without this restraint escalation becomes a cheap substitute for
   deciding and the benchmark has a degenerate optimum.

8. **Chargebacks are rare (4% of the corpus).** A rate anywhere near the other
   archetypes would make refusing to ship the winning strategy, which is not how
   card economics work.

## The fault model

9. **Six of seven families are profile-controlled; late reversal is not.** A
   chargeback is a new fact about the world, not a mis-delivered old one, and it
   cannot be switched on for an existing log without changing the task. It is
   carried by the `late_chargeback` archetype and ablated by removing that
   archetype. An earlier version listed it with the other six, where it fired
   zero times in 1,605 episodes.

10. **Reordering is bounded to a 60-tick window and may never place a delivery
    before the event it describes.** Unbounded reordering is not a fault mode any
    queue exhibits. The causality violation was found by a test.

11. **A single intensity parameter (0.30) governs every family.** One number
    keeps the ablation honest: an arm's effect is not confounded with a different
    tuning.

12. **Agent-initiated events are exposed to the same faults** as world events,
    via a schedule derived from the episode seed, rather than travelling a clean
    private channel.

## The reference

13. **The reference is a finality oracle, not a clairvoyant.** It is told when
    and how the pending capture resolves and nothing else — in particular it does
    not know a chargeback is coming. Excess loss can therefore go negative on
    tasks where a later fact punishes a correct decision, and those are reported
    rather than clipped. `experiments/e6_oracle.py` searches 1,215 plans per task
    on a 40-task sample: after two defects were fixed, the reference is beaten
    only on the 2 `late_chargeback` tasks, which is the documented case.

14. **The reference takes irreversible action before determination on 86% of
    tasks.** It is entitled to; that is what being told the outcome means. The
    figure is reported as a direct measurement of the information advantage.

15. **Twin indistinguishability is *up to renaming of the case*.** Two tasks
    necessarily carry different identifiers and those appear inside the views.
    An agent is handed one case and told its references; it must not be able to
    tell which member of a pair it holds from anything else.

## Scope

16. **The corpus is 321 tasks**, inside the 250–500 the specification asks for.
    Larger corpora were not cheaper to justify: the twin-pair yield is now 100%,
    so the limit is archetype coverage rather than sample size.

17. **`pass^k` uses k=5.** Enough to expose the reliability collapse in the
    polling policies (54.0% → 17.4%) without making the sweep expensive.

18. **No real payment provider was contacted.** Delivery semantics, latencies
    and batch cadence are chosen to be plausible; they are not measured against a
    production system.
