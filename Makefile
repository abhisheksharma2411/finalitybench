# FinalityBench -- an effect-level benchmark for agent decisions under delayed
# and conflicting financial finality.
#
#   make setup        create the virtualenv
#   make services     start Postgres (optional; everything falls back to JSONL)
#   make data         generate the corpus and load it into the store
#   make test         unit tests and property checks
#   make experiments  run E1-E6 and write results/
#   make models       run E7, the language-model arm (needs GEMINI_API_KEY)
#   make figures      regenerate figures from results/
#   make tables       regenerate LaTeX tables and macros from results/
#   make paper        build paper/finalitybench.pdf
#   make arxiv        build and verify a self-contained arXiv submission
#   make reproduce    all of the above, from a clean tree

PY  := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup services data test experiments models figures tables paper arxiv \
        reproduce clean distclean

setup: $(PY)

$(PY):
	python3 -m venv .venv
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -r requirements.txt

# Optional. The store falls back to newline-delimited JSON under results/store
# when no database answers, so no target below depends on this one.
services:
	docker compose up -d
	@echo "waiting for postgres..."
	@for i in $$(seq 1 30); do \
	  docker compose exec -T postgres pg_isready -U finality -d finalitybench >/dev/null 2>&1 && break; \
	  sleep 1; \
	done
	@docker compose ps

data: setup
	$(PY) -c "import sys; sys.path.insert(0,'src'); \
	from finalitybench.tasks import build_splits; \
	from finalitybench.store import open_store; \
	from pathlib import Path; \
	s = build_splits(); st = open_store(); \
	[ (c.save(Path('data')/f'{n}.json'), st.put_corpus(c)) for n, c in s.items() ]; \
	print('store:', st.info().backend); \
	[print(n, c.stats()['n_tasks'], 'tasks', c.stats()['n_pairs'], 'pairs', c.stats()['fingerprint']) for n, c in s.items()]"

test: setup
	$(PY) -m pytest

experiments: setup
	cd experiments && ../$(PY) run_all.py

# Separate from `experiments` because it needs a credential and a quota, and
# because a failed model run should not fail a reproduction of everything else.
models: setup
	@test -n "$$GEMINI_API_KEY" || { echo "GEMINI_API_KEY not set; skipping E7"; exit 0; }
	cd experiments && ../$(PY) -u e7_models.py

figures: setup
	$(PY) figures/make_figures.py

tables: setup
	$(PY) paper/make_tables.py

paper: tables figures
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error finalitybench.tex
	@echo "built paper/finalitybench.pdf"

arxiv: paper
	$(PY) paper/make_arxiv.py

# Clean-room end-to-end. Everything after `distclean` is regenerated.
reproduce: distclean setup data test experiments figures tables paper
	@echo
	@echo "reproduce complete -- paper/finalitybench.pdf"

clean:
	rm -rf paper/*.aux paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk \
	       paper/*.bbl paper/*.blg .pytest_cache src/**/__pycache__

# results/e7_models.json is deliberately preserved: the model arm needs an API
# key and free-tier quota, so a clean-room run cannot regenerate it and deleting
# it would silently drop the model results from the paper.
distclean: clean
	find results -name '*.json' ! -name 'e7_models.json' -delete
	rm -rf results/store figures/*.pdf paper/tables paper/numbers.tex \
	       paper/finalitybench.pdf data/*.json
