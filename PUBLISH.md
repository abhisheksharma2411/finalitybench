# Publishing

Everything below is a one-step command. Nothing in the build, the tests or the
experiments needs network access, so this can be done at any time.

## 1. Push to GitHub

No GitHub credential was available in the environment where this was built, so
the repository exists locally with commits and a tag. To publish:

```bash
cd ~/Downloads/papers/finalitybench

# authenticate once (either works)
gh auth login                       # interactive
export GH_TOKEN=<a fresh token>     # or a token with `repo` scope

gh repo create abhisheksharma2411/finalitybench \
  --public \
  --source=. \
  --description "An effect-level benchmark for agent decisions under delayed and conflicting financial finality" \
  --push

git push origin v1.0.0
gh release create v1.0.0 \
  --title "FinalityBench v1.0.0" \
  --notes-file RELEASE_NOTES.md
```

If a token is pasted on a command line, rotate it afterwards at
<https://github.com/settings/tokens>. Do not let it reach `.git/config`; use
`GH_TOKEN` as an environment variable, which is what the commands above assume.

## 2. Mint the Zenodo DOI

Turn the repository on at <https://zenodo.org/account/settings/github/> **before**
creating the release — the webhook fires only for releases published after the
toggle. If the release already exists, delete and recreate it, or deposit
manually.

Zenodo reads `CITATION.cff`. Two things that repository's reader is strict
about, learned the hard way on the companion HoldSpec artifact:

- `date-released` must be **unquoted** (`2026-09-02`, not `"2026-09-02"`).
  Quoting it fails the whole file with `Citation metadata load failed`.
- `abstract` must be a plain quoted string, not a folded scalar.

Both are already correct in `CITATION.cff`.

## 3. Put the DOI into the paper

```bash
.venv/bin/python scripts/insert_doi.py 10.5281/zenodo.NNNNNNNN
make paper
```

This replaces `ZENODO_DOI_PLACEHOLDER` in the Artifact Availability section and
updates `CITATION.cff`. It is idempotent.

## 4. arXiv

```bash
make arxiv     # writes paper/finalitybench-arxiv.tar.gz, verified standalone
```

The tarball is self-contained: figures are flattened to the submission root and
path references rewritten, because arXiv unpacks everything into one directory.
The build is verified by compiling it in a scratch directory containing nothing
else.

- **Primary category:** `cs.AI`. Cross-list `cs.SE` and `cs.DC`.
- **Abstract:** paste `paper/arxiv_abstract.txt` (1,843 characters, under the
  1,920 limit, macros already resolved).
- **Compiler:** pdfLaTeX.
- **BibTeX:** not needed; the paper uses an inline `thebibliography`.

Endorsement is per subject class. If `cs.AI` is not available, `cs.SE` is the
natural second choice for this paper and `cs.DC` a reasonable third.
