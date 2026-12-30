# FinalityBench v1.0.0

> **Added on `main` after v1.0.1:** language-model results (E7), on 2026-09-04.
> See the README and `results/e7_models.json`. The accuracy and paired rankings
> now disagree in 7 places, not 6. The notes below describe v1.0.0 as released.

An executable benchmark for agent decisions under delayed and conflicting
financial finality.

## What is in it

- **Environment.** A hidden canonical event log projected into four operational
  systems — payment processor, double-entry ledger, ERP, bank feed — through
  independently faulted delivery streams. Six fault families are profile-
  controlled; a seventh is carried by an archetype.
- **Corpus.** 321 tasks over 9 archetypes, including **45 verified twin pairs**:
  tasks whose four system views are identical at the decision instant, whose
  authoritative probes both return `unknown`, and whose correct actions are
  opposite. Verified against every evaluation seed.
- **Oracle.** Grading on executed monetary effects, reported as the shortfall
  against a privileged finality reference, validated by exhaustive plan search.
- **Policies.** Nine, from random to a privileged reference, including a
  verify-before-retry runtime with a finality gate.
- **Model adapter.** Complete and tested against recorded transcripts. Not yet
  run against a model at this release.

## Results

14,445 graded episodes. The finality gate reaches 85.4% exact with $31.37 mean
excess loss and is the only policy whose accuracy survives pass^5. A
ship-on-first-sign policy is second-best by accuracy and worst in the suite by
paired loss; accuracy ranking and paired ranking disagree in 6 places.

## Reproducing

```bash
make reproduce
```

Runs from a clean tree in about two and a half minutes: corpus, 35 tests, six
experiments, three figures, five tables, and the 8-page paper. Postgres is
optional; the store falls back to JSONL.

MIT licensed.
