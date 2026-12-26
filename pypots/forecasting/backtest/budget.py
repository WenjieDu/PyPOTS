"""Estimate and account for forecasting candidate training costs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math
from collections import Counter

from ...utils.logging import silent_logging
from ...utils.refusals import refusal
from .candidates import IneligibleCandidate
from .configuration import _candidate_config, _override_paths

STOP_REASONS = ("patience", "max_epochs", "budget", "over_budget", "failed")


def capped_epochs(name, value, limit):
    """The epochs asked for a candidate, within the limit that all candidates share."""
    if type(value) is not int or value < 1:
        raise refusal(
            ValueError(f"Set a positive integer for the epochs of {name}."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "epochs", "check": "positive_integer", "minimum": 1},
        )
    return min(value, limit)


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


@silent_logging()
def _measure(record, name, config, splits, device, seed, cap, *, build, probe):
    model = build(name, config, splits[0], device, seed, cap)
    record["max_epochs"] = model.epochs
    record.update(probe(model, *splits))
    record["estimated_seconds"] = record["seconds_per_epoch"] * model.epochs


def _improving(epochs, best):
    """Whether the best epoch is among the last ones, so that more training might have helped."""
    return best is not None and 0 <= epochs - best <= 2


def training_end(model, max_epochs):
    """How training ended. A model that completed its last epoch was not cut short by the budget."""
    epochs = getattr(model, "_epochs_completed", None)
    stopped = model.training_time_exceeded and epochs is not None and epochs < max_epochs
    return {"epochs": epochs, "best_epoch": model.best_epoch, "budget_stopped": bool(stopped)}


def budget_stop_lines(name, runs):
    """Say in a report which training RUNS of a candidate, each a record with its epoch limit, the budget cut short."""
    stopped = [(run["epochs"], run["best_epoch"], limit) for run, limit in runs if run.get("budget_stopped")]
    if not stopped:
        return []
    improving = sum(_improving(epochs, best) for epochs, best, _ in stopped)
    if len(runs) > 1:
        text = f"The budget stopped the training of {len(stopped)} of its {len(runs)} models"
        text += f" ({improving} still improving)." if improving else "."
    else:
        epochs, best, limit = stopped[0]
        text = f"The budget stopped its training after {epochs} of {limit} epochs; the best epoch was {best}."
        text += " It was still improving." if improving else ""
    return ["", f"- {name}. {text}" + (" A lower score does not show that this method is worse." if improving else "")]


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
    # A tuned candidate reports its best trial, but any trial that the budget cut short could have become the best.
    still_improving = (reason == "budget" and _improving(epochs, best)) or any(
        trial["still_improving"] for trial in record.get("trials", ())
    )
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
    return {
        "remaining_seconds": max(0.0, seconds_left),
        "policy": "finish_current_epoch",
        "overrun_seconds": max(0.0, -seconds_left),
    }


def budget_summary(budget_seconds, seconds_left, records):
    """Summarize the measured costs of this selection."""
    counts = Counter(row.get("stop_reason") for row in records)
    return {
        **soft_budget_fields(seconds_left),
        "budget_seconds": budget_seconds,
        "training_seconds_used": sum(
            trial.get("training_seconds", 0.0) for row in records for trial in row.get("trials", (row,))
        ),
        "budget_used_seconds": budget_seconds - seconds_left,
        "stop_reasons": {reason: counts[reason] for reason in STOP_REASONS},
    }
