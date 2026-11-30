"""Bounded CLI views of saved backtest receipts and progress."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import csv
import hashlib
import json
import shlex
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock, Timeout

SECTIONS = ("summary", "validation", "cost", "test", "entities")
PAGE_SIZE = 10
COLUMNS = {
    "validation": ("method", "status", "macro_mae", "macro_rmse"),
    "cost": (
        "method",
        "seconds_per_epoch",
        "actual_seconds_per_epoch",
        "epochs",
        "best_epoch",
        "stop_reason",
        "still_improving",
    ),
    "test": ("method", "macro_mae", "macro_rmse"),
    "comparisons": ("baseline", "macro_mae_skill", "macro_rmse_skill", "interval_95"),
    "entities": ("method", "entity", "mae", "rmse", "scored_positions"),
}


def _read(path):
    return json.loads(path.read_bytes())


def _receipt(run, name, digest):
    raw = (run / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Artifact hash mismatch for {name}. Restore the original {name} listed in manifest.json.")
    return json.loads(raw)


def _read_receipts(run, *, selection=False, test=False):
    try:
        manifest = _read(run / "manifest.json")
    except FileNotFoundError as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(run)])
        raise ValueError(
            f"Missing manifest.json. Run {inspect}; resume selection with --resume if interrupted."
        ) from error
    if manifest.get("version") != 2:
        raise ValueError("A version 2 selection receipt is required. Run backtest select with a new --output_dir.")
    if manifest.get("selection_status") != "completed":
        raise ValueError("Selection is incomplete. Repeat the original backtest select command with --resume.")
    hashes = manifest["artifacts"]
    selected = _receipt(run, "selection.json", hashes["selection.json"]) if selection else None
    tested = None
    active = manifest["active_test"]
    if test and active is not None:
        attempt = manifest["test_access"][active]
        if attempt["status"] == "completed":
            if attempt["selection_sha256"] != hashes["selection.json"] or (
                attempt["artifacts"]["test.json"] != hashes["test.json"]
            ):
                raise ValueError("Test receipt does not match the selection and test artifacts. Inspect manifest.json.")
            tested = _receipt(run, "test.json", hashes["test.json"])
    return selected, tested, hashes


def next_steps_view(steps, *, offset=0, commands=False):
    result = {key: steps[key] for key in ("budget", "tuning", "message", "add_candidates") if key in steps}
    for key, limit, columns in (
        ("untried_eligible_models", 8, ("method", "estimated_seconds")),
        (
            "inconclusive_candidates",
            1 if commands else 8,
            ("method", "message", "command") if commands else ("method",),
        ),
    ):
        if key in steps:
            rows = steps[key]
            result[key] = [{col: row[col] for col in columns if col in row} for row in rows[offset : offset + limit]]
            if offset + limit < len(rows):
                result[f"{key}_next_offset"] = offset + limit
    return result


def _metrics_row(method, metrics, section):
    return {"method": method, **{key: metrics.get(key) for key in COLUMNS[section] if key != "method"}}


def _validation_rows(selection):
    return [
        {
            **_metrics_row(row["method"], row.get("validation", {}), "validation"),
            "status": row["status"],
            **({"message": row["message"][:300]} if row.get("message") else {}),
        }
        for row in [*selection["baselines"], *selection["candidates"]]
    ]


def _cost_rows(selection):
    return [{key: row.get(key) for key in COLUMNS["cost"]} for row in selection["candidates"]]


def test_comparisons(comparison):
    return [
        {
            "baseline": name,
            "macro_mae_skill": row["skill"]["macro_mae"],
            "macro_rmse_skill": row["skill"]["macro_rmse"],
            "interval_95": row["bootstrap"]["interval_95"],
        }
        for name, row in comparison.items()
    ]


def _test_rows(tested):
    methods = {tested["selected_method"]: tested["selected"], **tested["baselines"]}
    return [_metrics_row(method, row["metrics"], "test") for method, row in methods.items()]


def _entity_rows(tested):
    methods = {
        tested["selected_method"]: tested["selected"],
        **tested["baselines"],
        **tested["non_selected_candidates"],
    }
    return [
        {"method": method, "entity": entity, **metrics}
        for method, row in methods.items()
        for entity, metrics in row.get("metrics", {}).get("per_entity", {}).items()
    ]


def _page(rows, offset):
    end = offset + PAGE_SIZE
    return {"rows": rows[offset:end], "total": len(rows), "next_offset": end if end < len(rows) else None}


def show_run(run, section, offset):
    selected, tested, _ = _read_receipts(run, selection=section in SECTIONS[:3], test=section in SECTIONS[3:])
    if section == "summary":
        return {
            "status": selected["status"],
            "selected_method": selected["selected_method"],
            **({"baselines_only": True} if selected.get("baselines_only") else {}),
            "budget": selected["budget"],
            "next_steps": next_steps_view(selected["next_steps"], offset=offset, commands=True),
        }
    if section == "validation":
        return _page(_validation_rows(selected), offset)
    if section == "cost":
        return _page(_cost_rows(selected), offset)
    if tested is None:
        return {"status": "not_tested"}
    if section == "test":
        return {
            "status": tested["status"],
            "selected_method": tested["selected_method"],
            "rows": _test_rows(tested),
            "comparisons": test_comparisons(tested["comparison"]),
        }
    rows = _entity_rows(tested)
    path = Path(tempfile.mkdtemp(prefix="pypots-backtest-")) / "entities.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS["entities"])
        writer.writeheader()
        writer.writerows(rows)
    return {**_page(rows, offset), "csv": str(path)}


def _value(value, markdown):
    if value is None:
        return "-"
    if isinstance(value, list):
        return f"[{', '.join(_value(item, markdown) for item in value)}]"
    if isinstance(value, float) and not markdown:
        return f"{value:.6g}"
    return str(value).replace("\r", " ").replace("\n", " ")


def table(section, rows, *, markdown=False):
    columns = COLUMNS[section]
    labels = {
        "seconds_per_epoch": "Est. s/epoch",
        "actual_seconds_per_epoch": "Act. s/epoch",
        "macro_mae": "Macro MAE",
        "macro_rmse": "Macro RMSE",
        "macro_mae_skill": "Macro MAE skill",
        "macro_rmse_skill": "Macro RMSE skill",
        "interval_95": "95% paired MAE difference",
        "mae": "MAE",
        "rmse": "RMSE",
    }
    titles = [labels.get(key, key.replace("_", " ").capitalize()) for key in columns]
    values = [[_value(row.get(key), markdown) for key in columns] for row in rows]
    if markdown:
        return "\n".join(
            "| " + " | ".join(cell.replace("\\", "\\\\").replace("|", "\\|") for cell in row) + " |"
            for row in [titles, ["---"] * len(titles), *values]
        )
    widths = [max(map(len, column)) for column in zip(titles, *values, strict=True)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in [titles, *values]
    )


def render_report(run):
    selection, tested, hashes = _read_receipts(run, selection=True, test=True)

    def source(name):
        return f"Source `{run / name}` (SHA-256 `{hashes[name]}`)."

    inconclusive = [
        row["method"]
        for row in selection["candidates"]
        if row.get("stop_reason") == "budget" and row["still_improving"]
    ]
    parts = [
        "## Backtest",
        f"Selected method `{selection['selected_method']}`.",
        "### Validation",
        source("selection.json"),
        table("validation", _validation_rows(selection), markdown=True),
        "### Cost",
        source("selection.json"),
        table("cost", _cost_rows(selection), markdown=True),
        "Inconclusive comparisons (budget stopped while still improving) — "
        + (", ".join(inconclusive) or "none")
        + ".",
        "### Test",
    ]
    if tested is None:
        parts.append("No completed test receipt.")
    else:
        parts.extend(
            [
                source("test.json"),
                table("test", _test_rows(tested), markdown=True),
                table("comparisons", test_comparisons(tested["comparison"]), markdown=True),
            ]
        )
    return "\n\n".join(parts) + "\n"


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
    state = _read(run / "run.json") if (run / "run.json").is_file() else {}
    manifest = _read(run / "manifest.json") if (run / "manifest.json").is_file() else {}
    identity = state.get("identity", {})
    planned = {f"{name}/{variant}" for name in state.get("candidates", {}) for variant in identity.get("variants", [])}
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
                    last_error = {"method": method, "message": last["message"][:300]}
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
