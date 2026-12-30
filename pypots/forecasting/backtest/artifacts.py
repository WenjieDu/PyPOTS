"""Lock and track PyPOTS model-training runs and checkpoints."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import platform
import shlex
from contextlib import contextmanager
from datetime import datetime, timezone

import ai4ts
import numpy as np
import torch
from ai4ts.evaluation.receipts import artifact_hashes, read_json, write_json, write_text
from filelock import FileLock, Timeout

from ... import __version__
from ...utils.refusals import refusal

__all__ = ["write_json"]


@contextmanager
def run_lock(output):
    """Serialize selection, test access and verification of a run."""
    try:
        with FileLock(output / ".lock", timeout=0):
            yield
    except Timeout as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(output)])
        raise refusal(
            ValueError(f"Another backtest command is using this run. Check {inspect} and retry after it finishes."),
            "WORKFLOW_OCCUPIED",
            variant="wait",
            message="Another command holds the backtest workflow lock.",
            details={"workflow": "backtest"},
        ) from error


def is_system_file(path):
    """Recognize macOS metadata without trusting a link with the same name."""
    return (
        (path.name.startswith("._") or path.name == ".DS_Store")
        and not path.is_symlink()
        and path.is_file()
        and path.stat().st_nlink == 1
    )


@contextmanager
def lock_run(output, resume):
    """Require an explicit resume for existing runs."""
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        state = output / "run.json"
        if resume and not state.is_file():
            raise ValueError("--resume needs an existing backtest run. Start with a new --output_dir.")
        if not resume and any(
            path.name not in (".lock", ".training.log", "estimate.json")
            for path in output.iterdir()
            if not is_system_file(path)
        ):
            raise ValueError("Use --resume for an existing run or choose a new --output_dir.")
        yield state


def progress(output, event, method, *, budget_seconds, budget_used_seconds, **details):
    """Record one complete progress event, even if the process is killed during a write."""
    path = output / "progress.jsonl"
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    value = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "method": method,
        "budget_seconds": budget_seconds,
        "budget_used_seconds": budget_used_seconds,
        "remaining_seconds": max(0.0, budget_seconds - budget_used_seconds),
        **details,
    }
    write_text(path, previous + json.dumps(value, allow_nan=False) + "\n")


def recorded_budget(output):
    path = output / "progress.jsonl"
    if not path.is_file():
        return 0.0
    last_line = path.read_text(encoding="utf-8").splitlines()[-1]
    return json.loads(last_line)["budget_used_seconds"]


def read_candidate(directory):
    record = read_json(directory / "result.json")
    if record.pop("artifact_hashes", None) != artifact_hashes(directory, ("result.json",)):
        raise refusal(
            ValueError(f"Candidate artifacts changed in {directory}. Restore them or choose a new --output_dir."),
            "RUN_RESUME_MISMATCH",
            variant="bound_config_changed",
            details={"field": "candidate_artifacts"},
        )
    return record


def versions():
    return {
        "pypots": __version__,
        "ai4ts": ai4ts.__version__,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
