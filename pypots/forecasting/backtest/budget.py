"""Estimate and account for forecasting candidate training costs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math
from collections import Counter

from .candidates import IneligibleCandidate
from .configuration import _candidate_config, _override_paths

STOP_REASONS = ("patience", "max_epochs", "budget", "over_budget", "failed")


def _time_share(seconds_left, candidates_left):
    return max(seconds_left, 0.0) / candidates_left


def _estimate_candidates(
    names, variants, configs, splits, properties, device, seed, cap, seconds_left, measure, schedule=None
):
    rows = []
    total = sum(len(schedule[name]) for name in names) if schedule else len(names) * len(variants)
    for name in names:
        arms = schedule[name] if schedule else variants
        paths = _override_paths(configs, name, arms)
        for variant in arms:
            share = _time_share(seconds_left, total - len(rows))
            row = {
                "method": f"{name}/{variant}",
                "model": name,
                "variant": variant,
                "time_share_seconds": share,
                "seconds_per_epoch": None,
                "epochs_allowed": None,
                "max_epochs": None,
                "predicted_outcome": None,
            }
            try:
                config = _candidate_config(name, variant, properties, paths[variant], device, scheduled=bool(schedule))
                measure(row, name, config, splits[variant], device, seed, cap)
            except Exception as error:  # noqa: BLE001 - isolate candidate configuration and probe failures
                _record_probe_error(row, error)
            else:
                cost, epochs = row["seconds_per_epoch"], row["max_epochs"]
                allowed = epochs if row["estimated_seconds"] <= share else math.floor(share / cost)
                outcome = "fits" if allowed == epochs else "likely_budget_stopped" if allowed else "over_budget"
                row.update(epochs_allowed=allowed, predicted_outcome=outcome)
                if outcome == "fits":
                    seconds_left -= row["estimated_seconds"]
                elif allowed:
                    # Selection charges the epoch during which the deadline is reached.
                    seconds_left -= math.ceil(share / cost) * cost
            rows.append(row)
    return rows


def _measure(record, name, config, splits, device, seed, cap, *, build, probe):
    model = build(name, config, splits[0], device, seed, cap)
    record["max_epochs"] = model.epochs
    record.update(probe(model, *splits))
    record["estimated_seconds"] = record["seconds_per_epoch"] * model.epochs


def _record_cost(record):
    if record["status"] == "trained":
        run = record["trials"][record["best_trial"]] if "best_trial" in record else record
        reason = run.get("stop_reason")
        if reason is None:
            if run["epochs"] >= run["max_epochs"]:
                reason = "max_epochs"
            else:
                reason = "budget" if run["budget_stopped"] else "patience"
    else:
        reason = "over_budget" if record["status"] == "over_budget" else "failed"
    epochs, best = record["epochs"], record.get("best_epoch")
    still_improving = reason == "budget" and best is not None and 0 <= epochs - best <= 2
    estimated = record.get("seconds_per_epoch")
    training_seconds = record.get("training_seconds")
    actual = training_seconds / epochs if training_seconds is not None and epochs else None
    record.update(
        stop_reason=reason,
        still_improving=still_improving,
        actual_seconds_per_epoch=actual,
        estimate_ratio=actual / estimated if actual is not None and estimated else None,
    )


def _record_probe_error(record, error):
    _record_error(record, "ineligible" if isinstance(error, IneligibleCandidate) else "invalid_config", error)


def _record_error(record, status, error):
    record.update(status=status, error_type=type(error).__name__, message=str(error) or type(error).__name__)


def soft_budget_fields(seconds_left):
    return {"policy": "finish_current_epoch", "overrun_seconds": max(0.0, -seconds_left)}


def budget_summary(budget_seconds, seconds_left, records):
    """Summarize the measured costs of this selection."""
    counts = Counter(row.get("stop_reason") for row in records)
    return {
        **soft_budget_fields(seconds_left),
        "budget_seconds": budget_seconds,
        "training_seconds_used": sum(
            trial.get("training_seconds", 0.0) for row in records for trial in row.get("trials", (row,))
        ),
        "budget_seconds_used": budget_seconds - seconds_left,
        "seconds_remaining": max(seconds_left, 0.0),
        "stop_reasons": {reason: counts[reason] for reason in STOP_REASONS},
    }
