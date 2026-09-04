"""The event store: Postgres when it is there, JSONL when it is not.

The canonical log is an append-only sequence, so it is stored as one, in a
table with a primary key on ``(run_id, seq)`` and no updates.  Keeping it in a
real database is not decoration: it is what lets the delivery schedule be
expressed as a join against it rather than as an in-memory list, and it is how
a reviewer can query which fault landed on which event without running Python.

Everything degrades to newline-delimited JSON under ``results/`` when there is
no database.  A run must not depend on a container being up, so the experiments
call :func:`open_store` and never branch on the answer.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_DSN = os.environ.get(
    "FINALITYBENCH_DSN",
    "postgresql://finality:finality@127.0.0.1:5455/finalitybench",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus (
    split          TEXT PRIMARY KEY,
    master_seed    BIGINT      NOT NULL,
    n_tasks        INT         NOT NULL,
    fingerprint    TEXT        NOT NULL,
    stats          JSONB       NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS task (
    split       TEXT   NOT NULL,
    task_id     TEXT   NOT NULL,
    archetype   TEXT   NOT NULL,
    outcome     TEXT   NOT NULL,
    amount      BIGINT NOT NULL,
    resolvable  BOOLEAN NOT NULL,
    twin_of     TEXT,
    spec        JSONB  NOT NULL,
    PRIMARY KEY (split, task_id)
);

-- The hidden truth.  Append-only by construction: there is no UPDATE anywhere
-- in this module, and (run_id, seq) is unique.
CREATE TABLE IF NOT EXISTS canonical_event (
    run_id   TEXT   NOT NULL,
    seq      INT    NOT NULL,
    t        INT    NOT NULL,
    kind     TEXT   NOT NULL,
    case_id  TEXT   NOT NULL,
    amount   BIGINT NOT NULL,
    ref      TEXT   NOT NULL,
    meta     JSONB  NOT NULL,
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE IF NOT EXISTS delivery (
    run_id     TEXT NOT NULL,
    event_seq  INT  NOT NULL,
    system     TEXT NOT NULL,
    at_t       INT  NOT NULL,
    copy       INT  NOT NULL,
    mutation   TEXT NOT NULL,
    PRIMARY KEY (run_id, event_seq, system, copy)
);

CREATE TABLE IF NOT EXISTS grade (
    run_id        TEXT   NOT NULL,
    experiment    TEXT   NOT NULL,
    split         TEXT   NOT NULL,
    task_id       TEXT   NOT NULL,
    policy        TEXT   NOT NULL,
    seed          INT    NOT NULL,
    profile       TEXT   NOT NULL,
    excess_loss   BIGINT NOT NULL,
    exact         BOOLEAN NOT NULL,
    premature     BOOLEAN NOT NULL,
    duplicate_eff BOOLEAN NOT NULL,
    payload       JSONB  NOT NULL,
    PRIMARY KEY (run_id, task_id, policy, seed)
);

CREATE INDEX IF NOT EXISTS grade_experiment_idx ON grade (experiment, policy);
CREATE INDEX IF NOT EXISTS delivery_system_idx  ON delivery (run_id, system, at_t);
"""


@dataclass
class StoreInfo:
    backend: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"backend": self.backend, "detail": self.detail}


class JsonlStore:
    """The fallback.  Same interface, one file per table."""

    backend = "jsonl"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def info(self) -> StoreInfo:
        return StoreInfo("jsonl", str(self.root))

    def _write(self, table: str, rows: Iterable[dict[str, Any]]) -> int:
        path = self.root / f"{table}.jsonl"
        n = 0
        with path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                n += 1
        return n

    def reset(self, tables: Sequence[str]) -> None:
        for table in tables:
            (self.root / f"{table}.jsonl").unlink(missing_ok=True)

    def put_corpus(self, corpus) -> None:
        stats = corpus.stats()
        self._write("corpus", [stats])
        self._write("task", [
            {"split": corpus.split, "task_id": c.task_id, "archetype": c.archetype,
             "outcome": c.outcome, "amount": c.amount, "resolvable": c.resolvable,
             "twin_of": c.twin_of, "spec": c.as_dict()}
            for c in corpus.cases
        ])

    def put_run(self, run_id: str, log, schedule) -> None:
        self._write("canonical_event", [
            {"run_id": run_id, **e.as_dict()} for e in log
        ])
        self._write("delivery", [
            {"run_id": run_id, "event_seq": d.event_seq, "system": d.system,
             "at_t": d.at_t, "copy": d.copy, "mutation": d.mutation}
            for d in schedule.deliveries
        ])

    def put_grades(self, run_id: str, experiment: str, split: str, profile: str,
                   grades: Iterable[Any]) -> int:
        return self._write("grade", [
            {"run_id": run_id, "experiment": experiment, "split": split,
             "policy": g.policy, "task_id": g.task_id, "seed": g.seed,
             "profile": profile, "excess_loss": g.excess_loss, "exact": g.exact,
             "premature": g.premature, "duplicate_eff": g.duplicate_effect,
             "payload": g.as_dict()}
            for g in grades
        ])

    def close(self) -> None:
        return None


class PostgresStore:
    """The real thing."""

    backend = "postgres"

    def __init__(self, dsn: str) -> None:
        import psycopg  # imported lazily so the core stays dependency-free

        self._conn = psycopg.connect(dsn, autocommit=True)
        self._dsn = dsn
        with self._conn.cursor() as cur:
            cur.execute(SCHEMA)

    def info(self) -> StoreInfo:
        with self._conn.cursor() as cur:
            cur.execute("SELECT version()")
            version = cur.fetchone()[0].split(",")[0]
        return StoreInfo("postgres", version)

    def reset(self, tables: Sequence[str]) -> None:
        with self._conn.cursor() as cur:
            for table in tables:
                cur.execute(f"TRUNCATE TABLE {table}")

    def put_corpus(self, corpus) -> None:
        stats = corpus.stats()
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO corpus (split, master_seed, n_tasks, fingerprint, stats) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (split) DO UPDATE SET "
                "master_seed=EXCLUDED.master_seed, n_tasks=EXCLUDED.n_tasks, "
                "fingerprint=EXCLUDED.fingerprint, stats=EXCLUDED.stats",
                (corpus.split, corpus.master_seed, stats["n_tasks"],
                 stats["fingerprint"], json.dumps(stats)),
            )
            cur.executemany(
                "INSERT INTO task (split, task_id, archetype, outcome, amount, "
                "resolvable, twin_of, spec) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (split, task_id) DO NOTHING",
                [(corpus.split, c.task_id, c.archetype, c.outcome, c.amount,
                  c.resolvable, c.twin_of, json.dumps(c.as_dict()))
                 for c in corpus.cases],
            )

    def put_run(self, run_id: str, log, schedule) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO canonical_event (run_id, seq, t, kind, case_id, amount, "
                "ref, meta) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(run_id, e.seq, e.t, e.kind, e.case, e.amount, e.ref,
                  json.dumps(e.meta)) for e in log],
            )
            cur.executemany(
                "INSERT INTO delivery (run_id, event_seq, system, at_t, copy, mutation) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(run_id, d.event_seq, d.system, d.at_t, d.copy, d.mutation)
                 for d in schedule.deliveries],
            )

    def put_grades(self, run_id: str, experiment: str, split: str, profile: str,
                   grades: Iterable[Any]) -> int:
        rows = [
            (run_id, experiment, split, g.task_id, g.policy, g.seed, profile,
             g.excess_loss, g.exact, g.premature, g.duplicate_effect,
             json.dumps(g.as_dict()))
            for g in grades
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO grade (run_id, experiment, split, task_id, policy, seed, "
                "profile, excess_loss, exact, premature, duplicate_eff, payload) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                rows,
            )
        return len(rows)

    def close(self) -> None:
        self._conn.close()


#: Repository root, so the fallback store lands in one place regardless of the
#: working directory. The experiments run from ``experiments/``, and a relative
#: default quietly created a second ``experiments/results/store`` that no reader
#: looked at.
_ROOT = Path(__file__).resolve().parents[2]


def open_store(root: Path | str | None = None, dsn: str | None = None):
    """Postgres if it answers, JSONL otherwise.  Never raises for want of a DB."""
    root = Path(root) if root is not None else _ROOT / "results" / "store"
    dsn = dsn or DEFAULT_DSN
    if os.environ.get("FINALITYBENCH_NO_DB") == "1":
        return JsonlStore(Path(root))
    try:
        return PostgresStore(dsn)
    except Exception:
        return JsonlStore(Path(root))
