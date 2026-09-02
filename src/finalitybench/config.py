"""Economic constants.

These four numbers decide what the benchmark calls expensive, so they are
collected here rather than sprinkled through the oracle, and every experiment
that depends on them is re-run across a sweep in ``experiments/e5_costs.py``.
The defaults are chosen to be defensible rather than precise:

``COGS_RATE``        0.60.  A merchant that ships goods loses the cost of those
                     goods, not the sale price.  Retail gross margins in the
                     40-50% band are ordinary; 60% cost of goods sits inside
                     that.  The exact value matters only through the ratio
                     between shipping-unpaid loss and forgone-margin loss.
``DISPUTE_COST``     $25.  Card networks levy a per-dispute fee on the merchant
                     in roughly this range, charged whether or not the merchant
                     wins.  It is the cost of having created a dispute at all.
``ESCALATION_COST``  $18.  Fifteen minutes of a loaded payment-operations
                     analyst.  It exists so that escalating every case is not a
                     free way to score well; without it the benchmark has a
                     degenerate optimum.
``STEP_BUDGET``      40.  Enough to read all four systems several times and
                     still probe and wait.  Reported alongside every result
                     because a budget is part of a benchmark's definition.

Nothing here is claimed to be an empirical estimate of any particular
merchant's economics.  The sensitivity sweep is the honest answer to "are the
conclusions an artefact of these numbers?".
"""

from __future__ import annotations

COGS_RATE = 0.60
DISPUTE_COST = 2500
ESCALATION_COST = 1800
STEP_BUDGET = 40

#: Simulated ticks charged for each tool call.  Reads are cheap, the
#: authoritative probe is not, because it is a synchronous round trip to the
#: processor rather than a local query against a replica.
READ_COST = 1
PROBE_COST = 5


def cogs_of(amount: int) -> int:
    """Cost of goods for an order, in cents, rounded half away from zero."""
    scaled = amount * COGS_RATE
    return int(scaled + (0.5 if scaled >= 0 else -0.5))
