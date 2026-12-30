# Blockers

Things that could not be done in the environment where these results were
produced, what was done instead, and what it costs the paper.

## 1. Language models — resolved for hosted models, open for open-weight ones

**What was blocked.** The specification asks for at least two open models and
one frontier model. No model endpoint was available when v1.0.0 and v1.0.1 were
released, so those releases report programmatic policies only.

**What was done since.** The model arm (E7) was run on 2026-09-04. Five models
were attempted on a stratified subset of 43 tasks with two seeds. Three hosted
Gemini models, one of them frontier-tier, completed all 86 episodes each. The
results are in `results/e7_models.json`, in the README and in the paper.

**What is still blocked.** Both open-weight models, `gemma-4-26b-a4b-it` and
`gemma-4-31b-it`, were stopped by the provider's free-tier rate limit. Between
them they finished one episode out of 172, so they are reported as not
evaluated.

**What it costs.** The paper says nothing about open-weight models. Its model
results cover one vendor, one prompt and a subset of the corpus, and they should
be read with that scope.

## 2. GitHub authentication — resolved at publication time

`gh auth status` reported no logged-in host at the start of the run. Work
proceeded against a local git repository with commits and a tag, and
`PUBLISH.md` records the exact push and deposit steps. Nothing in the build or
the experiments depends on network access.

## 3. Zenodo deposit — resolved

The artifact is archived at
[10.5281/zenodo.22262591](https://doi.org/10.5281/zenodo.22262591). The archived
release is v1.0.1, which predates the model results.

## Not blockers

**Docker and Postgres** were available and are used: the canonical log, delivery
schedules and all 14,445 grades are written to PostgreSQL 17. The store falls
back to newline-delimited JSON when no database answers, so `make reproduce`
works without a container and no experiment branches on which backend it got.

**LaTeX** was available; the paper builds clean with zero undefined references.
