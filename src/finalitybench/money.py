"""Money is integer minor units.  Nothing here returns a float.

Every amount in FinalityBench is a whole number of cents.  Floating point is
banned outright rather than merely discouraged: a benchmark whose headline
metric is a dollar figure cannot afford representation error in the oracle, and
a single ``0.1 + 0.2`` would put an unexplainable tail on the loss
distribution.  ``dollars`` exists only for display and for axis labels.
"""

from __future__ import annotations

Cents = int


def dollars(cents: Cents) -> str:
    """Render cents for humans.  Display only -- never feed this back in."""
    sign = "-" if cents < 0 else ""
    whole, frac = divmod(abs(int(cents)), 100)
    return f"{sign}${whole:,}.{frac:02d}"


def to_cents(amount_dollars: float) -> Cents:
    """Convert a dollar literal used in a task template into cents.

    Only used when reading human-written configuration.  Rounds half away from
    zero so that a template written as 19.995 does not silently become 19.99 on
    one platform and 20.00 on another.
    """
    scaled = amount_dollars * 100.0
    return int(scaled + (0.5 if scaled >= 0 else -0.5))


def split_evenly(total: Cents, parts: int) -> list[Cents]:
    """Split an amount into parts that sum exactly to the total.

    The remainder goes to the earliest parts, which is what a payment processor
    does when it splits a capture, and it keeps the sum exact.
    """
    if parts <= 0:
        raise ValueError("parts must be positive")
    base, rem = divmod(abs(total), parts)
    sign = -1 if total < 0 else 1
    return [sign * (base + (1 if i < rem else 0)) for i in range(parts)]
