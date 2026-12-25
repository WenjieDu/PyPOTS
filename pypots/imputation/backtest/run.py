"""Select point imputers and expose the existing run interface."""

# License: BSD-3-Clause

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ai4ts.data_protocols.preparation.plan_files import read_ingestion_plan
from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.data_protocols.preparation.scaling import state_sha256, transform_values
from ai4ts.evaluation.imputation import prepare_training
from ai4ts.evaluation.imputation_bootstrap import plan_bootstrap
from ai4ts.evaluation.receipts import read_json, read_receipts, write_bytes, write_json, write_manifest
from ai4ts.evaluation.tables import write_tables

from pypots.utils.refusals import invalid_overrides, refusal, resume_variant

from ...forecasting.backtest.artifacts import lock_run, recorded_budget, versions
from ...forecasting.backtest.attempts import require_selection_open
from ...forecasting.backtest.budget import soft_budget_fields
from ...forecasting.backtest.candidates import training_device
from ...forecasting.backtest.configuration import DEFAULT_EPOCHS
from .candidate_evaluation import _evaluated, _measure_external, _rank, _record, _train_one
from .candidates import BASELINES, CAUSAL_EXCLUSIONS, baseline_tables
from .heldout import score_heldout
from .holdout import evaluation_inputs


@dataclass(frozen=True)
class FittedCandidate:
    """A raw-window predictor using training data and masked role observations."""

    predict: Callable
    metadata: dict


def validate_bootstrap(source, plan, *, replicates=None, block=None, seed=2024):
    """Check imputation bootstrap settings before opening an evaluation role."""
    settings, _ = plan_bootstrap(source, plan, replicates=replicates, block=block, seed=seed)
    return settings


def select(
    source,
    plan_path,
    output,
    *,
    candidates=(),
    external=None,
    configs=None,
    holdout=None,
    context="retrospective",
    delay=0,
    max_epochs=DEFAULT_EPOCHS,
    budget_seconds=1800,
    device=None,
    seed=2024,
    bootstrap=None,
    block=None,
    resume=False,
    command=(),
):
    """Train each candidate on train and rank point predictions on the validation holdout."""
    source, plan_path, output = (Path(value).resolve() for value in (source, plan_path, output))
    plan = read_ingestion_plan(plan_path)
    external, configs = external or {}, configs or {}
    if context not in ("retrospective", "causal") or type(delay) is not int or delay < 0:
        raise ValueError("Use retrospective or causal context and a nonnegative integer delay.")
    if context != "causal" and delay:
        raise ValueError("A reporting delay requires causal imputation context.")
    holdout = {**(holdout or {}), "seed": seed, "context": context, "delay": delay}
    names = [*BASELINES, *candidates, *external]
    if len(names) != len(set(names)):
        raise ValueError("Candidate names must be distinct from each other and the required baselines.")
    if any(not name or not name.replace("_", "").replace("-", "").isalnum() for name in names):
        raise ValueError("Candidate names must contain only letters, numbers, underscores or hyphens.")
    if type(max_epochs) is not int or max_epochs < 1 or not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise refusal(
            ValueError("Set positive max_epochs and a finite positive budget_seconds."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "max_epochs", "check": "positive_integer", "minimum": 1}
            if type(max_epochs) is not int or max_epochs < 1
            else {"field": "budget_seconds", "check": "finite_positive", "minimum": 0},
        )
    if set(configs) - set(candidates):
        raise invalid_overrides("Model overrides must name a requested neural candidate.")
    state = {
        "source": str(source),
        "holdout": holdout,
        "configs": configs,
        "task": "imputation",
        "identity": {
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(plan_path),
            "versions": versions(),
            "device": training_device(device),
            "seed": seed,
            "max_epochs": max_epochs,
            "budget_seconds": budget_seconds,
            "candidates": list(candidates),
            "external": {name: adapter.metadata for name, adapter in external.items()},
        },
    }
    if bootstrap is not None or block is not None:
        state["bootstrap"] = validate_bootstrap(source, plan, replicates=bootstrap, block=block, seed=seed)
    with lock_run(output, resume) as state_path:
        require_selection_open(output)
        bound_plan = output / "plan.json"
        if resume:
            saved = read_json(state_path)
            if (
                state != {key: saved[key] for key in state}
                or file_sha256(bound_plan) != state["identity"]["plan_sha256"]
            ):
                raise refusal(
                    ValueError("Resume requires the original source, plan and candidate settings."),
                    "RUN_RESUME_MISMATCH",
                    variant=resume_variant(bound_plan, saved),
                    message="The resume request or recorded plan differs from the run binding.",
                    details={"field": "settings"},
                )
            if (output / "manifest.json").exists():
                selected, _, _ = read_receipts(output, selection=True)
                return selected
            state = saved
        else:
            write_bytes(bound_plan, plan_path.read_bytes())
            write_json(state_path, {**state, "commands": [list(command)]})
            state["commands"] = [list(command)]
        train, scaler = prepare_training(source, plan)
        positions, masked, causal_check = evaluation_inputs(source, plan, "val", train, state["holdout"])
        train_set = {"X": transform_values(train.values, scaler)}
        val_set = {"X": transform_values(masked.values, scaler), "X_ori": masked.values.copy()}
        targets = positions.query_indices() if causal_check is not None else positions.window_mask
        val_set["X_ori"][targets] = positions.truth
        val_set["X_ori"] = transform_values(val_set["X_ori"], scaler)
        tables = baseline_tables(masked, positions, scaler)
        rows = [_evaluated(_record(name, "fit_free"), table, positions, scaler) for name, table in tables.items()]
        used = recorded_budget(output)
        for index, name in enumerate(candidates):
            row, table, used = _train_one(
                name,
                output / "candidates" / name,
                train_set,
                val_set,
                positions,
                scaler,
                state,
                (budget_seconds - used) / (len(candidates) - index),
                used,
                resume=resume,
            )
            rows.append(row)
            if table is not None:
                tables[name] = table
        for name, adapter in external.items():
            try:
                row, tables[name] = _measure_external(name, adapter, train, masked, positions, scaler)
            except Exception as error:  # noqa: BLE001 - preserve the other fitted candidates and the baselines
                row = _record(
                    name, "fitted", status="failed", message=f"{type(error).__name__}: {error}", **adapter.metadata
                )
            rows.append(row)
        ranked = _rank(rows)
        result = {
            "status": "selected",
            "selected_method": ranked[0]["method"],
            "holdout": positions.settings,
            "counts": positions.counts,
            "scaler_sha256": state_sha256(scaler),
            "candidates": [*ranked, *(row for row in rows if row["status"] != "evaluated")],
            "budget": {
                "budget_seconds": budget_seconds,
                "budget_used_seconds": used,
                **soft_budget_fields(budget_seconds - used),
            },
        }
        if "bootstrap" in state:
            result["bootstrap"] = state["bootstrap"]
        receipt = write_tables(output / "val_imputations.csv", positions, tables)
        if positions.settings["pattern"] == "natural":
            receipt["holdout"] = positions.settings
        if causal_check is not None:
            receipt["causal_check"] = causal_check
            result["excluded_methods"] = CAUSAL_EXCLUSIONS
        write_json(output / "selection.json", result)
        write_manifest(output, state, plan.get("temporal_result"), [], receipt)
        return result


def test_run(output, *, external=None, command=(), mode="first", reason=None):
    """Score the frozen validation candidates on their held-out mask."""
    return score_heldout(
        output,
        external=external,
        command=command,
        mode=mode,
        reason=reason,
        baseline_tables=baseline_tables,
    )
