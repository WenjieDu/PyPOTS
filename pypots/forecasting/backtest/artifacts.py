"""Save a run's committed candidate receipts and source-bound manifest."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
import platform
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import ai4ts
import numpy as np
import torch
from ai4ts.data_protocols.registry import file_sha256
from filelock import FileLock, Timeout

from ... import __version__


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, contents):
    pending = path.with_name(f".{path.name}.tmp")
    pending.write_text(contents, encoding="utf-8")
    os.replace(pending, path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def lock_run(output, resume):
    """Serialize writers and require an explicit resume for existing runs."""
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".lock"
    try:
        with FileLock(lock_path, timeout=0):
            state = output / "run.json"
            if resume and not state.is_file():
                raise ValueError("--resume needs an existing backtest run. Start with a new --output_dir.")
            if not resume and any(path != lock_path for path in output.iterdir()):
                raise ValueError("Use --resume for an existing run or choose a new --output_dir.")
            yield state
    except Timeout as error:
        raise ValueError("Another select is writing this run. Wait for it or choose a new --output_dir.") from error


def progress(output, event, method, **details):
    """Record one complete progress event, even if the process is killed during a write."""
    path = output / "progress.jsonl"
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    value = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, "method": method, **details}
    write_text(path, previous + json.dumps(value, allow_nan=False) + "\n")


def recorded_budget(output):
    path = output / "progress.jsonl"
    if not path.is_file():
        return 0.0
    last_line = path.read_text(encoding="utf-8").splitlines()[-1]
    return json.loads(last_line)["budget_seconds_used"]


def artifact_hashes(directory, excluded=()):
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name not in excluded and not path.name.startswith(".")
    )
    return {path.relative_to(directory).as_posix(): file_sha256(path) for path in files}


def read_candidate(directory):
    record = read_json(directory / "result.json")
    if record.pop("artifact_hashes", None) != artifact_hashes(directory, ("result.json",)):
        raise ValueError(f"Candidate artifacts changed in {directory}. Restore them or choose a new --output_dir.")
    return record


def check_previous_manifest(output):
    path = output / "manifest.json"
    if path.is_file() and read_json(path)["artifacts"] != artifact_hashes(output, ("manifest.json",)):
        raise ValueError("Run artifacts changed. Restore them or choose a new --output_dir.")


def versions():
    return {
        "pypots": __version__,
        "ai4ts": ai4ts.__version__,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


def write_manifest(output: Path, state, temporal_result):
    """Hash run artifacts, excluding the manifest itself."""
    identity = state["identity"]
    manifest = {
        "version": 1,
        "commands": state["commands"],
        "versions": identity["versions"],
        "device": identity["device"],
        "seed": identity["seed"],
        "plan_sha256": identity["plan_sha256"],
        "source_sha256": identity["source_sha256"],
        "temporal_result": temporal_result,
        "artifacts": artifact_hashes(output, ("manifest.json",)),
    }
    write_json(output / "manifest.json", manifest)
