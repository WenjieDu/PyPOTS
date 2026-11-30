"""Save a run's committed candidate receipts and source-bound manifest."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
import platform
import shlex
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


def write_bytes(path, contents):
    pending = path.with_name(f".{path.name}.tmp")
    pending.write_bytes(contents)
    os.replace(pending, path)


def write_text(path, contents):
    write_bytes(path, contents.encode("utf-8"))


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def run_lock(output):
    """Serialize selection, test access and verification of a run."""
    try:
        with FileLock(output / ".lock", timeout=0):
            yield
    except Timeout as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(output)])
        raise ValueError(
            f"Another backtest command is using this run. Check {inspect} and retry after it finishes."
        ) from error


@contextmanager
def lock_run(output, resume):
    """Require an explicit resume for existing runs."""
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        state = output / "run.json"
        if resume and not state.is_file():
            raise ValueError("--resume needs an existing backtest run. Start with a new --output_dir.")
        if not resume and any(
            path.name not in (".lock", ".training.log", "estimate.json") for path in output.iterdir()
        ):
            raise ValueError("Use --resume for an existing run or choose a new --output_dir.")
        yield state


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
        if path.is_file()
        and path.relative_to(directory).as_posix() not in excluded
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )
    return {path.relative_to(directory).as_posix(): file_sha256(path) for path in files}


def read_candidate(directory):
    record = read_json(directory / "result.json")
    if record.pop("artifact_hashes", None) != artifact_hashes(directory, ("result.json",)):
        raise ValueError(f"Candidate artifacts changed in {directory}. Restore them or choose a new --output_dir.")
    return record


TEST_ARTIFACTS = ("test.json", "test_forecasts.csv", "test_registry.json")


def check_artifacts(output, manifest, *, ignore=()):
    expected = {name: digest for name, digest in manifest["artifacts"].items() if name not in ignore}
    actual = artifact_hashes(output, ("manifest.json", *ignore))
    for name in sorted(expected.keys() | actual.keys()):
        if expected.get(name) != actual.get(name):
            raise ValueError(f"Artifact hash mismatch for {name}. Restore the run artifacts or use a new run.")


def read_run(output):
    """Load a Phase B run and authenticate its source and plan before using them."""
    try:
        manifest = read_json(output / "manifest.json")
    except FileNotFoundError as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(output)])
        raise ValueError(
            f"Missing manifest.json. Run {inspect}; resume selection with --resume if interrupted."
        ) from error
    if manifest.get("version") != 2:
        raise ValueError("This run predates test access tracking. Run backtest select in a new directory.")
    if manifest.get("selection_status") != "completed":
        raise ValueError("Selection is incomplete. Repeat the original backtest select command with --resume.")
    state = read_json(output / "run.json")
    source = Path(state["source"])
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("Source SHA-256 mismatch. Restore the original source CSV.")
    if file_sha256(output / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Plan SHA-256 mismatch. Restore the bound plan.json.")
    return manifest, source, read_json(output / "plan.json")


def versions():
    return {
        "pypots": __version__,
        "ai4ts": ai4ts.__version__,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


def write_manifest(output: Path, state, temporal_result, access):
    """Hash run artifacts, excluding the manifest itself."""
    identity = state["identity"]
    manifest = {
        "version": 2,
        "selection_status": "completed",
        "test_access": access,
        "active_test": None,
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
