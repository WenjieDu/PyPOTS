"""Run and resume validation-based forecasting selection."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json
import math
import shlex
import shutil
from contextlib import nullcontext
from functools import partial
from time import monotonic

import numpy as np
from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation.positions import positions_from_registry, seasonal_period
from ai4ts.evaluation.receipts import write_bytes, write_json, write_manifest
from ai4ts.evaluation.scoring import FORECAST_SELECTION_METRICS, forecast_selection_winner, score
from ai4ts.evaluation.tables import prediction_table, write_tables

from ...cli.workflows.model_registry import list_available_models
from ...utils.refusals import refusal
from ...utils.tsa_cli_core import carries_contract
from .artifacts import lock_run, progress, read_candidate, recorded_budget, versions
from .baselines import baseline_predictions
from .budget import STOP_REASONS, _estimate_candidates, _measure, _record_cost, _time_share, budget_summary
from .candidate_training import _evaluate_candidate, _fit_candidate
from .candidates import build_candidate, probe_candidate, training_device
from .configuration import DEFAULT_EPOCHS, DEFAULT_PATIENCE, _candidate_config, _candidate_inputs, candidate_variants
from .data import prepare_validation
from .inputs import check_schedule, scheduled_inputs, scheduled_variants
from .recommendations import _inconclusive_candidates, _next_steps
from .selection_receipts import read_selection_run, selection_protocol, selection_summary
from .tuning import search_options

__all__ = [
    "DEFAULT_EPOCHS",
    "DEFAULT_PATIENCE",
    "STOP_REASONS",
    "SelectionUsageError",
    "_candidate_config",
    "_fit_candidate",
    "select",
]


class SelectionUsageError(ValueError):
    """The requested selection mode conflicts with the supplied options."""


def select(
    *,
    source,
    plan_path,
    candidates=None,
    configs,
    period,
    input_variants,
    budget_seconds,
    max_epochs,
    device,
    seed,
    output,
    resume,
    command,
    hpo_trials=0,
    search_space=None,
    estimate_only=False,
    baselines_only=False,
    diagnostics=None,
    on_candidate=None,
    orchestrate=None,
    orchestrator_id=None,
    selection_metric="macro_mae",
    tie_margin=0,
    variant_schedule=None,
):
    """Compare forecasting methods on validation and save a source-bound choice.

    Set baselines_only=True and omit candidates to evaluate without neural models.
    An orchestrator receives the validation positions, train-row IDs, raw source
    prefix, model tables and records before the selection receipt is written.
    It returns the tables, baseline records, candidate records and chosen row.
    """
    started = monotonic()
    if selection_metric not in FORECAST_SELECTION_METRICS:
        allowed = ", ".join(FORECAST_SELECTION_METRICS)
        raise SelectionUsageError(f"Invalid forecast selection metric {selection_metric!r}. Choose from: {allowed}.")
    if not math.isfinite(tie_margin) or tie_margin < 0:
        raise SelectionUsageError(f"Invalid forecast tie margin {tie_margin!r}. Give a finite nonnegative value.")
    if (orchestrate is None) != (orchestrator_id is None):
        raise ValueError("Supply an orchestrator and its stable ID together.")
    if baselines_only and candidates is not None:
        raise SelectionUsageError("--baselines_only and --candidates are mutually exclusive.")
    if baselines_only and estimate_only:
        raise SelectionUsageError("Drop --estimate_only with --baselines_only. There are no models to probe.")
    if not baselines_only and candidates is None:
        raise SelectionUsageError("Supply --candidates or use --baselines_only.")
    if not math.isfinite(budget_seconds) or budget_seconds <= 0:
        raise refusal(
            ValueError("Set --budget_seconds to a finite positive duration."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "budget_seconds", "check": "finite_positive", "minimum": 0},
        )
    if estimate_only and resume:
        raise SelectionUsageError("--estimate_only cannot be combined with --resume. Drop --resume to probe only.")
    device = training_device(device)
    if search_space and not hpo_trials:
        raise ValueError("--search_space requires --hpo_trials. Add --hpo_trials 10 or drop --search_space.")
    tuning_space = search_options(search_space) if search_space else None
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    try:
        validate_ingestion_plan(plan, source)
        if plan["request"]["task"] != "forecasting":
            raise ValueError("Run ai4ts-cli data plan --task forecasting with your original input and split options.")
        period = seasonal_period(plan, period)
    except (KeyError, TypeError, ValueError) as error:
        if carries_contract(error):
            raise  # a stated refusal of the plan, such as AI4TS's PLAN_NOT_READY, is reported as its wrapper
        raise ValueError(
            f"{error} Check errors and unresolved in --plan. Regenerate with ai4ts-cli data plan --task forecasting "
            "for the same --input and split if needed, or correct --seasonal_period."
        ) from error

    available = [] if baselines_only else list_available_models("forecasting")["forecasting"]
    names = [] if baselines_only else [name.strip() for name in candidates.split(",")]
    if len(names) != len(set(names)) or any(name not in available for name in names):
        raise ValueError("Use unique --candidates names from pypots-cli model list --task forecasting.")
    schedule = scheduled_inputs(plan, names, input_variants, variant_schedule)
    if schedule and hpo_trials:
        raise SelectionUsageError("Scheduled arms use frozen overrides. Drop --hpo_trials or use ordinary variants.")
    variants = candidate_variants(plan, input_variants)

    identity = {
        **schedule,
        **({"orchestrator": orchestrator_id} if orchestrator_id is not None else {}),
        **({"selection_metric": selection_metric} if selection_metric != "macro_mae" else {}),
        **({"tie_margin": tie_margin} if tie_margin else {}),
        "source_sha256": plan["source"]["sha256"],
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "versions": versions(),
        "device": device,
        "seed": seed,
        "input_variants": input_variants,
        "variants": variants,
        "seasonal_period": period,
        "budget_seconds": budget_seconds,
        "max_epochs": max_epochs,
        "hpo_trials": hpo_trials,
        "search_space_sha256": file_sha256(search_space) if search_space else None,
    }

    measure = partial(_measure, build=build_candidate, probe=probe_candidate)
    with lock_run(output, resume) as state_path, diagnostics if diagnostics is not None else nullcontext():
        if estimate_only:
            train, val, _ = prepare_validation(source, plan)
            splits, properties = _candidate_inputs(train, val, variants)
            seconds_left = budget_seconds if orchestrate is not None else budget_seconds - (monotonic() - started)
            estimate = _estimate_candidates(
                names,
                variants,
                configs,
                splits,
                properties,
                device,
                seed,
                max_epochs,
                seconds_left,
                measure,
                schedule.get("variant_schedule"),
            )
            result = {
                "status": "estimated",
                **schedule,
                "budget_seconds": budget_seconds,
                "estimated_seconds": sum(row.get("estimated_seconds", 0) for row in estimate),
                "estimate_scope": "anchor_configurations" if hpo_trials else "candidate_configurations",
                "candidates": estimate,
            }
            write_json(output / "estimate.json", result)
            return result

        manifest_path, previous, access, state, names, paths = read_selection_run(
            output, state_path, resume, identity, source, baselines_only, names, variants, configs
        )
        if schedule:
            check_schedule(state, plan)
            # Validate the actual, variant-specific configuration before publishing
            # a run or fitting any candidate, not after earlier arms have trained.
            train, val, raw = prepare_validation(source, plan)
            splits, properties = _candidate_inputs(train, val, variants)
            if "ModernTCN" in names:
                _candidate_config("ModernTCN", "full", properties, paths["ModernTCN"]["full"], device, scheduled=True)
        previously_spent = recorded_budget(output)

        training_started = started if orchestrate is None else None
        training_ended = None

        def remaining():
            if training_started is None:
                return budget_seconds - previously_spent
            ended = training_ended if training_ended is not None else monotonic()
            elapsed = ended - training_started
            return budget_seconds - previously_spent - elapsed

        def emit(event, method, **details):
            progress(
                output,
                event,
                method,
                budget_seconds=budget_seconds,
                budget_used_seconds=budget_seconds - remaining(),
                **details,
            )

        state["commands"].append(list(command))
        if previous is not None:
            previous["selection_status"] = "incomplete"
            write_json(manifest_path, previous)
        state["source"] = str(source.resolve())
        write_json(state_path, state)
        emit("selection_started", None)
        write_bytes(output / "plan.json", plan_bytes)
        (output / "candidates").mkdir(exist_ok=True)
        if not hpo_trials:
            for pending in (output / "candidates").glob("*/.*.pending"):
                shutil.rmtree(pending)

        if not schedule:
            train, val, raw = prepare_validation(source, plan)
        registry = val["registry"]
        write_json(output / "val_registry.json", registry.to_dict())
        write_json(output / "scaler.json", train["scaler_state"])
        write_json(output / "task_state.json", train["task_state"])
        positions = positions_from_registry(raw, plan, "val", registry)
        train_rows = plan["split"]["rows"]["train"]
        timings = {}
        tables = baseline_predictions(
            raw, positions, train_rows, period["steps"], timings=timings if orchestrate is not None else None
        )
        baselines = []
        for method, table in tables.items():
            row = {"method": method, "status": "evaluated", "kind": "fit_free", "n_parameters": 0}
            if orchestrate is None:
                evaluation = score(table, positions, rmse=True, training_means=method == "persistence")
                row.update(validation=evaluation.pop("metrics"), **evaluation)
            else:
                row["elapsed_seconds"] = timings[method]
            baselines.append(row)

        if names and not schedule:
            splits, properties = _candidate_inputs(train, val, variants)
        records = []
        pending = [(name, variant) for name in names for variant in scheduled_variants(identity, name)]
        if orchestrate is not None and names:
            training_started = monotonic()
        for name in names:
            for variant in scheduled_variants(identity, name):
                directory = output / "candidates" / name / variant
                method = f"{name}/{variant}"
                if (directory / "result.json").is_file():
                    record = read_candidate(directory)
                    _record_cost(record)
                    emit("reused", method, status=record["status"], message=record.get("message", "")[:300])
                else:
                    left = sum(not (output / "candidates" / n / v / "result.json").is_file() for n, v in pending)
                    share = _time_share(remaining(), left)
                    deadline = monotonic() + share
                    if share > 0 and on_candidate is not None:
                        on_candidate(method)

                    def scoped(deadline=deadline):
                        return min(remaining(), deadline - monotonic())

                    scoped.share = share
                    record = _evaluate_candidate(
                        directory,
                        name,
                        variant,
                        method,
                        properties,
                        paths[name][variant],
                        splits[variant],
                        val,
                        positions,
                        device,
                        seed,
                        max_epochs,
                        scoped,
                        emit,
                        hpo_trials,
                        tuning_space,
                        selection_metric,
                        clock=monotonic,
                        measure=measure,
                        build=build_candidate,
                        scheduled=bool(schedule),
                    )
                records.append(record)
                if record["status"] == "trained":
                    tables[method] = prediction_table(
                        positions, np.load(directory / "predictions.npy", allow_pickle=False)
                    )
                for trial in record.get("trials", []):
                    if trial["status"] == "trained":
                        predictions = directory / "trials" / str(trial["number"]) / "predictions.npy"
                        tables[trial["forecast_column"]] = prediction_table(
                            positions, np.load(predictions, allow_pickle=False)
                        )

        if orchestrate is None:
            winner = forecast_selection_winner(
                [*baselines, *(row for row in records if row["status"] == "trained")],
                selection_metric,
                tie_margin,
            )
        else:
            training_ended = monotonic()
            tables, baselines, records, winner = orchestrate(raw, train_rows, positions, tables, baselines, records)
        status = "baseline_selected" if winner in baselines else "model_selected"
        next_steps = (
            _next_steps(
                available,
                names,
                variants,
                properties,
                splits,
                device,
                seed,
                max_epochs,
                remaining,
                build=build_candidate,
                probe=probe_candidate,
            )
            if orchestrate is None and status == "baseline_selected" and not baselines_only and not schedule
            else {}
        )
        if orchestrate is None and (baselines_only or any(row["still_improving"] for row in records)):
            options = {
                "input": source.resolve(),
                "plan": plan_path.resolve(),
                "configs": configs.resolve() if configs else None,
                "seasonal_period": period["value"] if period["source"] == "user" else None,
                "budget_seconds": budget_seconds if baselines_only else budget_seconds * 2,
                "max_epochs": max_epochs,
                "device": device,
                "seed": seed,
                "hpo_trials": hpo_trials or None,
                "search_space": search_space.resolve() if search_space else None,
            }
            args = ["pypots-cli", "backtest", "select"]
            for key, value in options.items():
                if value is not None:
                    args.extend((f"--{key}", str(value)))
            if baselines_only:
                args.extend(("--candidates", "DLinear", "--input_variants", input_variants))
                args.extend(("--output_dir", str(output.resolve()), "--resume"))
                next_steps.update(
                    message="No trained model took part. Use a new run directory to add candidates after test use.",
                    add_candidates=shlex.join(args),
                )
            else:
                next_steps["inconclusive_candidates"] = _inconclusive_candidates(records, args, output.resolve())
        result = {
            "status": status,
            "selected_method": winner["method"],
            **({"baselines_only": True} if baselines_only else {}),
            "protocol": selection_protocol(
                plan, train, registry, positions, identity, orchestrator_id, selection_metric, tie_margin
            ),
            "baselines": baselines,
            "candidates": records,
            "next_steps": next_steps,
        }
        if schedule:
            check_schedule(state, plan, result, output=output)
        protocol_receipt = write_tables(output / "val_forecasts.csv", positions, tables)

        budget = budget_summary(budget_seconds, remaining(), records)
        result["budget"] = budget
        write_json(output / "selection.json", result)
        progress(
            output,
            "selected",
            winner["method"],
            budget_seconds=budget_seconds,
            budget_used_seconds=budget["budget_used_seconds"],
            status=status,
        )
        write_manifest(output, state, plan.get("temporal_result"), access, protocol_receipt)

    return selection_summary(status, winner, baselines_only, baselines, records, budget, next_steps)
