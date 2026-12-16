"""Read forecasting selection progress from run artifacts."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock, Timeout

from .inputs import scheduled_variants


def _select_running(run):
    lock = run / ".lock"
    if lock.exists():
        try:
            with FileLock(lock, timeout=0):
                return False
        except Timeout:
            return True
    return False


def run_status(run):
    return _run_status(run, machine=False)


def _run_status(run, *, machine):
    from ai4ts.evaluation.receipts import read_json

    run = Path(run)
    state = read_json(run / "run.json") if (run / "run.json").is_file() else {}
    manifest = read_json(run / "manifest.json") if (run / "manifest.json").is_file() else {}
    identity = state.get("identity", {})
    planned = {
        f"{name}/{variant}" for name in state.get("candidates", {}) for variant in scheduled_variants(identity, name)
    }
    done, current, epoch, trial, last_error, last = set(), None, None, None, None, {}
    path = run / "progress.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                last = json.loads(line)
                event, method = last["event"], last["method"]
                if event in ("selection_started", "completed", "reused", "selected"):
                    current, epoch, trial = None, None, None
                if event in ("completed", "reused"):
                    done.add(method)
                if event in ("started", "training", "epoch"):
                    current, epoch, trial = method, last.get("epoch"), last.get("trial")
                if last.get("message"):
                    last_error = {"method": method, "message": last["message"] if machine else last["message"][:300]}
    finished = manifest.get("selection_status") == "completed"
    running = not finished and _select_running(run)
    elapsed = last.get("budget_seconds_used", 0)
    if running and last.get("timestamp"):
        elapsed += max(0, (datetime.now(timezone.utc) - datetime.fromisoformat(last["timestamp"])).total_seconds())
    return {
        "status": "finished" if finished else "running" if running else "interrupted" if state else "not_started",
        "done": len(done & planned),
        "remaining": len(planned - done),
        "current_candidate": current,
        "epoch": epoch,
        "trial": trial,
        "elapsed_seconds": elapsed,
        "budget_seconds": identity.get("budget_seconds"),
        "last_error": last_error,
    }
