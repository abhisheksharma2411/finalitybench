"""Shared plumbing for the experiment scripts.

Every experiment writes one JSON file under ``results/`` containing its
numbers, the corpus fingerprint, the seeds and the code version, so a figure or
a table can be regenerated without re-running anything and a reader can tell
which corpus a number came from.
"""

from __future__ import annotations

import hashlib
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


def git_revision() -> dict[str, str]:
    """Full commit SHA and whether the tree was dirty when this ran.

    The short form was used at first, and every published result file recorded
    ``unversioned`` -- because the experiments were run three minutes before
    the repository's first commit, when there was no HEAD to name. A reader
    could not map a result to a revision, which is the whole point of recording
    one. The value now distinguishes "no commit yet" from "commit unknown", and
    records uncommitted changes rather than silently pretending the tree was
    clean.
    """
    info = {"commit": "uncommitted", "dirty": "unknown"}
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=5)
        if head.returncode == 0 and head.stdout.strip():
            info["commit"] = head.stdout.strip()
        status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=5)
        if status.returncode == 0:
            info["dirty"] = "yes" if status.stdout.strip() else "no"
    except Exception:
        pass
    return info


def config_hash() -> str:
    """Hash of the economic constants and evaluation seeds a result depends on."""
    from finalitybench import config
    from finalitybench.world import EVAL_SEEDS

    blob = json.dumps({
        "COGS_RATE": config.COGS_RATE, "DISPUTE_COST": config.DISPUTE_COST,
        "ESCALATION_COST": config.ESCALATION_COST, "STEP_BUDGET": config.STEP_BUDGET,
        "READ_COST": config.READ_COST, "PROBE_COST": config.PROBE_COST,
        "EVAL_SEEDS": list(EVAL_SEEDS),
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def provenance(**extra: Any) -> dict[str, Any]:
    from finalitybench import __version__

    revision = git_revision()
    return {
        "version": __version__,
        "git_commit": revision["commit"],
        "git_dirty": revision["dirty"],
        "config_hash": config_hash(),
        "command": " ".join(sys.argv),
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
