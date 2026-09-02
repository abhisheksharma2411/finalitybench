"""FinalityBench: an effect-level benchmark for agent decisions under delayed
and conflicting financial finality.

The package is deliberately dependency-free at its core.  Only the test runner,
the figures and the optional Postgres event store need anything outside the
standard library, so an evaluation can be reproduced on a bare interpreter.
"""

__version__ = "1.0.0"
