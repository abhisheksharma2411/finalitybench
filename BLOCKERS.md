# Blockers

Things that could not be done in the environment where these results were
produced, what was done instead, and what it costs the paper.

## 1. No language model endpoint — unresolved, and it is the significant one

**What was blocked.** The specification asks for at least two open models and
one frontier model to be evaluated. No model API credentials were available. An
attempt to inspect the environment for a configured endpoint was correctly
refused by the sandbox as a credential scan, and no further attempt was made:
hunting for keys is not something a benchmark harness should do, and using a
credential found lying in an environment would be wrong regardless of whether it
worked.

**What was done instead.** The model arm is unrun and stated as unrun — in the
abstract, in the limitations section, and here. Nine programmatic policies were
evaluated instead, spanning from random to a privileged reference, and they are
described as what they are: hand-written procedures, not stand-ins for agents
that reason. The ReAct and reflection policies are ablations of the *control
structure* with no language model in them, included precisely so that the
contribution of the loop shape can be separated from whatever reasons inside it.

The adapter (`src/finalitybench/llm_agent.py`) is complete: observation
rendering, the tool schema in the shape a tool-calling API expects, a strict
parser that rejects unknown tools rather than coercing them, and the same
`Policy` surface every other policy implements. It is exercised end to end in
the test suite against a replayed transcript. It raises
`LLMBackendUnavailable` when no backend is supplied and never degrades to a
heuristic.

**What it costs.** The paper cannot say anything about how any model performs.
It claims only that the environment, the pairing construction and the oracle
work, demonstrated on policies we wrote. Any reader wanting model numbers has to
supply a backend and re-run; that is one class with one method.

## 2. GitHub authentication — resolved at publication time

`gh auth status` reported no logged-in host at the start of the run. Work
proceeded against a local git repository with commits and a tag, and
`PUBLISH.md` records the exact push and deposit steps. Nothing in the build or
the experiments depends on network access.

## 3. Zenodo deposit — deferred

No Zenodo token was configured. The DOI placeholder in the paper's Artifact
Availability section is filled in by `scripts/insert_doi.py` once the deposit
exists, which is the same one-step process used for the companion HoldSpec
artifact.

## Not blockers

**Docker and Postgres** were available and are used: the canonical log, delivery
schedules and all 14,445 grades are written to PostgreSQL 17. The store falls
back to newline-delimited JSON when no database answers, so `make reproduce`
works without a container and no experiment branches on which backend it got.

**LaTeX** was available; the paper builds clean with zero undefined references.
