"""Shared plumbing for the experiment scripts.

Every experiment writes one JSON file under ``results/`` containing its
numbers, the corpus fingerprint, the seeds and the code version, so a figure or
a table can be regenerated without re-running anything and a reader can tell
which corpus a number came from.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "unversioned"
    except Exception:
        return "unversioned"


def provenance(**extra: Any) -> dict[str, Any]:
    from finalitybench import __version__

    return {
        "version": __version__,
        "git": git_revision(),
        "python": platform.python_version(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }


def save(name: str, payload: dict[str, Any]) -> Path:
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=False))
    print(f"  wrote {path.relative_to(ROOT)}")
    return path


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def banner(title: str) -> None:
    print(f"\n=== {title} ===")
