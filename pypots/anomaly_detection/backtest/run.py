"""Select anomaly detectors and expose the existing run interface."""

# License: BSD-3-Clause

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation.anomaly import build_plan, build_positions, rank_csv
from ai4ts.evaluation.anomaly_bootstrap import plan_bootstrap as validate_bootstrap
from ai4ts.evaluation.receipts import (
    artifact_hashes,
    read_json,
    read_receipts,
    require_plan_kind,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.tables import prediction_table, write_tables

from pypots.utils.refusals import invalid_overrides, refusal, resume_variant

from ...forecasting.backtest.artifacts import lock_run, read_candidate, versions
from ...forecasting.backtest.attempts import require_selection_open
from ...forecasting.backtest.budget import soft_budget_fields
from ...forecasting.backtest.candidates import training_device
from ...forecasting.backtest.configuration import DEFAULT_EPOCHS
from .candidates import _identity, _run_one
from .heldout import test_run

__all__ = ["ExternalCandidate", "select", "test_run", "validate_bootstrap"]


@dataclass(frozen=True)
class ExternalCandidate:
    """Describe an external detector called with unlabelled observations only."""

    kind: str
    predict: Callable
    metadata: dict
    describe: Callable | None = None


def _primary(row):
    metrics = row["metrics"]
    value = metrics.get("point_pr_auc", metrics.get("top1_accuracy"))
    return (-value if value is not None else float("inf"), -metrics.get("point_f1", 0), row["method"])


def select(
    source,
    output,
    *,
    plan=None,
    candidates=(),
    external=None,
    configs=None,
    max_epochs=DEFAULT_EPOCHS,
    budget_seconds=1800,
    window=32,
    device=None,
    bootstrap=None,
    block=None,
    independent_entities=False,
    detector_per_entity=False,
    resume=False,
    command=(),
):
    """Prepare positions and fit all requested candidates on the validation side."""
    source, output = Path(source).resolve(), Path(output).resolve()
    plan = build_plan(source) if plan is None else plan
    require_plan_kind(plan, "anomaly")
    external, configs = external or {}, configs or {}
    names = [*external, *candidates]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not name.replace("_", "").replace("-", "").isalnum() for name in names)
    ):
        raise ValueError("Use distinct nonempty anomaly candidate names with letters, numbers, underscores or hyphens.")
    if set(configs) - set(candidates):
        raise invalid_overrides("Only requested neural candidates accept constructor overrides.")
    if any(adapter.kind not in ("fit_free", "fitted") for adapter in external.values()):
        raise ValueError("External candidate kinds must be fit_free or fitted.")
    if type(window) is not int or window < 2 or type(max_epochs) is not int or max_epochs < 1:
        raise refusal(
            ValueError("Use window >= 2 and max_epochs >= 1."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "window", "check": "positive_integer", "minimum": 2}
            if type(window) is not int or window < 2
            else {"field": "max_epochs", "check": "positive_integer", "minimum": 1},
        )
    if not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise refusal(
            ValueError("Use a finite positive training budget."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "budget_seconds", "check": "finite_positive", "minimum": 0},
        )
    with lock_run(output, resume) as state_path:
        require_selection_open(output)
        saved = read_json(state_path) if resume else None
        settings = None
        if saved is None or "bootstrap" in saved or bootstrap is not None or block is not None or independent_entities:
            settings = validate_bootstrap(
                source, plan, replicates=bootstrap, block=block, independent_entities=independent_entities
            )
        bound_plan = output / "plan.json"
        if resume:
            if plan != read_json(bound_plan):
                raise refusal(
                    ValueError("Resume requires the original anomaly plan."),
                    "RUN_RESUME_MISMATCH",
                    variant=resume_variant(bound_plan, saved),
                    message="The resume request or recorded plan differs from the run binding.",
                    details={"field": "plan"},
                )
        else:
            write_json(bound_plan, plan)
        identity = {
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(bound_plan),
            "versions": versions(),
            "seed": plan["seed"],
            "device": training_device(device),
            "window": window,
            "max_epochs": max_epochs,
            "detector_per_entity": detector_per_entity,
            "budget_seconds": budget_seconds,
            "neural": list(candidates),
            "external": _identity(external),
        }
        state = {
            "source": str(source),
            "mode": plan["mode"],
            "task": "anomaly_detection",
            "identity": identity,
            "configs": configs,
            "commands": [list(command)],
        }
        if settings is not None:
            state["bootstrap"] = settings
        if resume:
            if {**saved, "commands": state["commands"]} != state:
                raise refusal(
                    ValueError("Resume requires the original source, candidates, runtime and settings."),
                    "RUN_RESUME_MISMATCH",
                    variant=resume_variant(bound_plan, saved),
                    message="The resume request or recorded plan differs from the run binding.",
                    details={"field": "settings"},
                )
            state = saved
            if (output / "manifest.json").is_file():
                result, _, _ = read_receipts(output, selection=True)
                return result
        else:
            write_json(state_path, state)
        positions, inputs = build_positions(source, plan, "val")
        rows, tables = [], {}
        remaining, trainers = budget_seconds, len(candidates)
        for name in names:
            folder = output / "candidates" / name
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "result.json").is_file():
                row = read_candidate(folder)
                table = (
                    prediction_table(positions, np.load(folder / "scores.npy", allow_pickle=False))
                    if row["status"] == "evaluated"
                    else None
                )
            else:
                allotted = remaining / trainers if name in candidates else None
                row, table = _run_one(name, folder, inputs, positions, state, external, allotted)
                if table is not None:
                    np.save(folder / "scores.npy", table.values, allow_pickle=False)
                write_json(folder / "result.json", {**row, "artifact_hashes": artifact_hashes(folder)})
            rows.append(row)
            if table is not None:
                tables[name] = table
            if name in candidates:
                remaining -= row["elapsed_seconds"]
                trainers -= 1
        if not tables:
            raise ValueError("All anomaly candidates failed. Inspect the candidate result receipts.")
        ranked = plan["mode"] == "unlabelled"
        selected = (
            None if ranked else min((row for row in rows if row["status"] == "evaluated"), key=_primary)["method"]
        )
        if ranked:
            rank_csv(output / "ranks.csv", positions, tables, plan["anomaly_rate"])
        result = {
            "status": "ranked" if ranked else "selected",
            "selected_method": selected,
            "plan": plan,
            "candidates": rows,
            "budget": {
                "budget_seconds": budget_seconds,
                "budget_used_seconds": budget_seconds - remaining,
                **soft_budget_fields(remaining),
            },
        }
        if settings is not None:
            result["bootstrap"] = settings
        if ranked:
            result["message"] = "Accuracy cannot be measured without labels."
        receipt = write_tables(output / "val_anomaly_scores.csv", positions, tables)
        write_json(output / "selection.json", result)
        write_manifest(output, state, None, [], receipt)
        return result
