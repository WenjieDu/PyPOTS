"""Select sample-task candidates and expose the existing run interface."""

# License: BSD-3-Clause

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation.classification_bootstrap import plan_bootstrap
from ai4ts.evaluation.receipts import (
    check_artifacts,
    read_json,
    read_receipts,
    require_plan_kind,
    write_bytes,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.samples import build_positions, load_split, validate_source, write_tables

from pypots.utils.refusals import invalid_overrides, refusal, resume_variant

from ..forecasting.backtest.artifacts import lock_run, progress, versions
from ..forecasting.backtest.attempts import require_selection_open
from ..forecasting.backtest.budget import soft_budget_fields
from ..forecasting.backtest.candidates import training_device
from ..forecasting.backtest.configuration import DEFAULT_EPOCHS
from .candidate_evaluation import _description, _ranking, _validation_candidate
from .candidates import SamplePrediction, fit_neural, ineligible_models
from .heldout import test_run

__all__ = ["SampleCandidate", "select", "test_run", "validate_bootstrap"]


@dataclass(frozen=True)
class SampleCandidate:
    """External adapter receiving training input and label-free evaluation measurements."""

    predict: Callable[..., SamplePrediction]
    metadata: dict
    kind: str = "fitted"


def validate_bootstrap(source, plan, **options):
    """Check classification resampling settings and return the receipt fields."""
    settings, _ = plan_bootstrap(source, plan, **options)
    return settings


def select(
    source,
    plan_path,
    output,
    *,
    task,
    candidates=(),
    external=None,
    configs=None,
    max_epochs=DEFAULT_EPOCHS,
    budget_seconds=1800,
    device=None,
    seed=None,
    bootstrap=None,
    block=None,
    independent_samples=False,
    resume=False,
    command=(),
):
    """Fit requested candidates and compare them on the frozen validation role."""
    source, plan_path, output = (Path(item).resolve() for item in (source, plan_path, output))
    plan = read_json(plan_path)
    require_plan_kind(plan, "sample")
    if plan["protocol"] != task or (seed is not None and seed != plan["seed"]):
        raise ValueError("The task and seed must agree with the sample plan.")
    explicit_bootstrap = bootstrap is not None or block is not None or independent_samples
    if task != "classification" and explicit_bootstrap:
        raise refusal(
            ValueError("Bootstrap settings apply only to classification."),
            "BOOTSTRAP_DECLARATION_INVALID",
            variant="correct",
            details={"field": "bootstrap", "check": "task", "task": task},
        )
    validate_source(source, plan)
    external, configs = external or {}, configs or {}
    candidates = list(candidates)
    names = [*external, *candidates]
    if (
        not names
        or len(set(names)) != len(names)
        or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or "__" in name or name in {"sample", "truth"}
            for name in names
        )
    ):
        raise ValueError("Supply distinct candidate names using letters, numbers, underscores or hyphens.")
    if set(configs) - set(candidates) or any(not isinstance(value, dict) for value in configs.values()):
        raise invalid_overrides("Configs must map requested neural candidate names to constructor options.")
    if type(max_epochs) is not int or max_epochs < 1 or not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise refusal(
            ValueError("Set positive max_epochs and a finite positive budget_seconds."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "max_epochs", "check": "positive_integer", "minimum": 1}
            if type(max_epochs) is not int or max_epochs < 1
            else {"field": "budget_seconds", "check": "finite_positive", "minimum": 0},
        )
    identity = {
        "source_sha256": plan["source_sha256"],
        "plan_sha256": file_sha256(plan_path),
        "versions": {**versions(), "scikit-learn": version("scikit-learn")},
        "device": training_device(device),
        "seed": plan["seed"],
        "task": task,
        "candidates": candidates,
        "external": _description(external),
        "max_epochs": max_epochs,
        "budget_seconds": budget_seconds,
    }
    state = {"task": task, "source": str(source), "identity": identity, "configs": configs}
    with lock_run(output, resume) as state_path:
        require_selection_open(output)
        bound_plan = output / "plan.json"
        saved = read_json(state_path) if resume else None
        if task == "classification" and (saved is None or "bootstrap" in saved or explicit_bootstrap):
            state["bootstrap"] = validate_bootstrap(
                source, plan, independent_samples=independent_samples, replicates=bootstrap, block=block
            )
        if resume:
            if state != {key: saved.get(key) for key in state} or file_sha256(bound_plan) != identity["plan_sha256"]:
                raise refusal(
                    ValueError("Resume requires the original source, plan and candidate settings."),
                    "RUN_RESUME_MISMATCH",
                    variant=resume_variant(bound_plan, saved),
                    message="The resume request or recorded plan differs from the run binding.",
                    details={"field": "settings"},
                )
            if (output / "manifest.json").exists():
                check_artifacts(output, read_json(output / "manifest.json"))
                return read_receipts(output, selection=True)[0]
            state = saved
        else:
            write_bytes(bound_plan, plan_path.read_bytes())
            state["commands"] = [list(command)]
            write_json(state_path, state)
        train, val = (load_split(source, plan, role) for role in ("train", "val"))
        positions = build_positions(source, plan, "val")
        root = output / "candidates"
        root.mkdir(exist_ok=True)
        rows, tables, used = [], {}, 0.0
        remaining = len(candidates)
        for name in names:
            adapter = external.get(name)
            if adapter is None:
                seconds = (budget_seconds - used) / remaining
                remaining -= 1

                def evaluate(folder, name=name, seconds=seconds):
                    return fit_neural(name, train, val, plan, identity, configs.get(name, {}), folder, seconds)

                metadata = {"kind": "trained", "source": "pypots"}
            else:
                seconds = budget_seconds - used

                def evaluate(_, adapter=adapter):
                    return adapter.predict(train, val.values), {}

                metadata = {"source": "agentictsa", **identity["external"][name]}
            row, table = _validation_candidate(
                name, root, positions, evaluate=evaluate, metadata=metadata, seconds=seconds
            )
            used += row["elapsed_seconds"]
            progress(output, row["status"], name, budget_seconds=budget_seconds, budget_used_seconds=used)
            rows.append(row)
            if table is not None:
                tables[name] = table
        if not tables:
            errors = "; ".join(f"{row['method']}: {row.get('message', row['status'])}" for row in rows)
            raise refusal(
                ValueError(f"No candidate produced validation predictions. {errors}"),
                "VALIDATION_PREDICTIONS_MISSING",
                variant="correct",
            )
        ranked = _ranking(rows, plan)
        result = {
            "status": "selected" if plan["has_labels"] else "evaluated_without_selection",
            "selected_method": ranked[0]["method"] if plan["has_labels"] else None,
            "sample_count": len(positions.ids),
            "candidates": ranked,
            "ineligible_models": ineligible_models(task),
            "budget": {
                "budget_seconds": budget_seconds,
                "budget_used_seconds": used,
                **soft_budget_fields(budget_seconds - used),
            },
        }
        if "bootstrap" in state:
            result["bootstrap"] = state["bootstrap"]
        receipt = write_tables(output / "val_predictions.csv", positions, tables)
        write_json(output / "selection.json", result)
        write_manifest(output, state, None, [], receipt)
        return result
