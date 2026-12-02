"""Run and resume validation-based forecasting selection."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json
import math
import shlex
import shutil
from collections import Counter
from contextlib import nullcontext
from time import monotonic

import numpy as np
from ai4ts.data_protocols.ingestion import validate_ingestion_plan
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.evaluation import FORECAST_PROTOCOL_VERSION
from ai4ts.evaluation.positions import positions_from_registry, seasonal_period
from ai4ts.evaluation.receipts import (
    TEST_ARTIFACTS,
    artifact_hashes,
    check_artifacts,
    read_json,
    require_unaccessed,
    write_bytes,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.scoring import (
    FORECAST_SELECTION_METRICS,
    forecast_selection_winner,
    raw_forecasts,
    score,
)
from ai4ts.evaluation.tables import prediction_table, write_tables

from ...cli.utils import list_available_models, load_config
from ...utils.logging import logger
from .artifacts import lock_run, progress, read_candidate, recorded_budget, versions
from .baselines import baseline_predictions
from .candidates import (
    IneligibleCandidate,
    build_candidate,
    forecast_config,
    forecast_properties,
    forecasting_device,
    probe_candidate,
)
from .data import model_data, prepare_validation
from .tuning import default_space, replay_trial, search_options, study_for_seed, trial_config

DEFAULT_EPOCHS = 100
DEFAULT_PATIENCE = 10
STOP_REASONS = ("patience", "max_epochs", "budget", "over_budget", "failed")


class SelectionUsageError(ValueError):
    """The requested selection mode conflicts with the supplied options."""


def select(
    *,
    source,
    plan_path,
    candidates=None,
    configs,
    period,
    targets_only,
    budget_seconds,
    max_epochs,
    device,
    seed,
    output,
    resume,
    command,
    force=False,
    tune_trials=0,
    search_space=None,
    estimate_only=False,
    baselines_only=False,
    diagnostics=None,
    on_candidate=None,
    orchestrate=None,
    orchestrator_id=None,
    selection_metric="macro_mae",
    tie_margin=0,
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
        raise ValueError("Set --budget_seconds to a finite positive duration.")
    if estimate_only and (resume or force):
        conflicting = " and ".join(flag for flag, used in (("--resume", resume), ("--force_reevaluate", force)) if used)
        raise ValueError(f"--estimate_only cannot be combined with {conflicting}. Drop {conflicting} to probe only.")
    device = forecasting_device(device)
    if search_space and not tune_trials:
        raise ValueError("--search_space requires --tune_trials. Add --tune_trials 10 or drop --search_space.")
    tuning_space = search_options(search_space) if search_space else None
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    try:
        validate_ingestion_plan(plan, source)
        if plan["request"]["task"] != "forecasting":
            raise ValueError("Run ai4ts-cli data plan --task forecasting with your original input and split options.")
        period = seasonal_period(plan, period)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{error} Check errors and unresolved in --plan. Regenerate with ai4ts-cli data plan --task forecasting "
            "for the same --input and split if needed, or correct --seasonal_period."
        ) from error

    available = [] if baselines_only else list_available_models("forecasting")["forecasting"]
    names = [] if baselines_only else [name.strip() for name in candidates.split(",")]
    if len(names) != len(set(names)) or any(name not in available for name in names):
        raise ValueError("Use unique --candidates names from pypots-cli model list --task forecasting.")
    has_covariates = plan["preview"]["train"]["X_shape"][-1] != len(plan["parameters"]["targets"])
    variants = [] if targets_only == "only" else ["full"]
    if targets_only in ("on", "only") or (targets_only == "auto" and has_covariates):
        variants.append("targets_only")

    identity = {
        **({"orchestrator": orchestrator_id} if orchestrator_id is not None else {}),
        **({"selection_metric": selection_metric} if selection_metric != "macro_mae" else {}),
        **({"tie_margin": tie_margin} if tie_margin else {}),
        "source_sha256": plan["source"]["sha256"],
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "versions": versions(),
        "device": device,
        "seed": seed,
        "variants": variants,
        "seasonal_period": period,
        "budget_seconds": budget_seconds,
        "max_epochs": max_epochs,
        "tune_trials": tune_trials,
        "search_space_sha256": file_sha256(search_space) if search_space else None,
    }
    with lock_run(output, resume) as state_path, diagnostics if diagnostics is not None else nullcontext():
        if estimate_only:
            train, val, _ = prepare_validation(source, plan)
            splits, properties = _candidate_inputs(train, val, variants)
            seconds_left = budget_seconds if orchestrate is not None else budget_seconds - (monotonic() - started)
            estimate = _estimate_candidates(
                names, variants, configs, splits, properties, device, seed, max_epochs, seconds_left
            )
            result = {
                "status": "estimated",
                "budget_seconds": budget_seconds,
                "estimated_seconds": sum(row.get("estimated_seconds", 0) for row in estimate),
                "estimate_scope": "anchor_configurations" if tune_trials else "candidate_configurations",
                "candidates": estimate,
            }
            write_json(output / "estimate.json", result)
            return result

        manifest_path = output / "manifest.json"
        previous = read_json(manifest_path) if manifest_path.is_file() else None
        access = previous.get("test_access", []) if previous is not None else []
        require_unaccessed(access, force, "select again")
        state = (
            read_json(state_path)
            if resume
            else {
                "identity": identity,
                "candidates": {},
                "commands": [],
                "source": str(source.resolve()),
            }
        )
        if state["identity"] != identity:
            raise ValueError(
                "Run inputs or execution settings changed. Use the original settings or a new --output_dir."
            )
        if baselines_only and state["candidates"]:
            raise ValueError("This run already has candidates. Use a new --output_dir for --baselines_only.")
        names = list(dict.fromkeys([*state["candidates"], *names]))
        paths = {name: _override_paths(configs, name, variants) for name in names}
        for name, options in paths.items():
            hashes = {variant: {path.name: file_sha256(path) for path in files} for variant, files in options.items()}
            if name in state["candidates"] and hashes != state["candidates"][name]:
                raise ValueError(
                    f"{name} configuration changed. Restore the original configs or use a new --output_dir."
                )
            state["candidates"][name] = hashes
        if previous is not None and previous.get("selection_status") == "completed":
            active = previous["active_test"]
            interrupted_test = active is not None and access[active]["status"] == "incomplete"
            check_artifacts(output, previous, ignore=TEST_ARTIFACTS if interrupted_test else ())
        if previous is not None:
            state["commands"] = previous["commands"]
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
            progress(output, event, method, budget_seconds_used=budget_seconds - remaining(), **details)

        state["commands"].append(list(command))
        if previous is not None:
            previous["selection_status"] = "incomplete"
            write_json(manifest_path, previous)
        state["source"] = str(source.resolve())
        write_json(state_path, state)
        emit("selection_started", None)
        write_bytes(output / "plan.json", plan_bytes)
        for name in TEST_ARTIFACTS:
            (output / name).unlink(missing_ok=True)
        (output / "candidates").mkdir(exist_ok=True)
        if not tune_trials:
            for pending in (output / "candidates").glob("*/.*.pending"):
                shutil.rmtree(pending)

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

        if names:
            splits, properties = _candidate_inputs(train, val, variants)
        records = []
        pending = [(name, variant) for name in names for variant in variants]
        if orchestrate is not None and names:
            training_started = monotonic()
        for name in names:
            for variant in variants:
                directory = output / "candidates" / name / variant
                method = f"{name}/{variant}"
                if (directory / "result.json").is_file():
                    record = read_candidate(directory)
                    _record_cost(record)
                    emit("reused", method, status=record["status"], message=record.get("message", "")[:300])
                else:
                    if on_candidate is not None:
                        on_candidate(method)
                    left = sum(not (output / "candidates" / n / v / "result.json").is_file() for n, v in pending)
                    share = _time_share(remaining(), left)
                    deadline = monotonic() + share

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
                        tune_trials,
                        tuning_space,
                        selection_metric,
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
            _next_steps(available, names, variants, properties, splits, device, seed, max_epochs, remaining)
            if orchestrate is None and status == "baseline_selected" and not baselines_only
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
                "tune_trials": tune_trials or None,
                "search_space": search_space.resolve() if search_space else None,
            }
            args = ["pypots-cli", "backtest", "select"]
            for key, value in options.items():
                if value is not None:
                    args.extend((f"--{key}", str(value)))
            if baselines_only:
                args.extend(("--candidates", "DLinear", "--targets_only", targets_only))
                args.extend(("--output_dir", str(output.resolve()), "--resume"))
                if access:
                    args.append("--force_reevaluate")
                next_steps.update(
                    message="No trained model took part. Adding candidates after test access requires --force_reevaluate.",
                    add_candidates=shlex.join(args),
                )
            else:
                next_steps["inconclusive_candidates"] = _inconclusive_candidates(records, args, output.resolve())
        result = {
            "status": status,
            "selected_method": winner["method"],
            **({"baselines_only": True} if baselines_only else {}),
            "protocol": {
                **({"orchestrator": orchestrator_id} if orchestrator_id is not None else {}),
                "version": FORECAST_PROTOCOL_VERSION,
                "positions_sha256": positions.sha256,
                "phase": "select",
                "task": "forecasting",
                "evaluation_role": "val",
                "preprocessing": "standard-v1",
                "selection_metric": selection_metric,
                **({"tie_margin": tie_margin} if tie_margin else {}),
                "scale": "raw",
                "time_basis": plan["time_basis"],
                "window_size": train["registry"].window_size,
                "window_stride": train["registry"].window_stride,
                "n_pred_steps": registry.n_pred_steps,
                "split_policy": plan["split"]["policy"],
                "target_features": registry.target_features,
                "input_variants": {variant: _feature_names(train, variant) for variant in variants},
                "seasonal_period": period,
                "budget_seconds": budget_seconds,
                "max_epochs": max_epochs,
                "tune_trials": tune_trials,
                "seed": seed,
                "device": device,
            },
            "baselines": baselines,
            "candidates": records,
            "next_steps": next_steps,
        }
        protocol_receipt = write_tables(output / "val_forecasts.csv", positions, tables)
        seconds_left = remaining()
        counts = Counter(row.get("stop_reason") for row in records)
        budget = {
            "budget_seconds": budget_seconds,
            "training_seconds_used": sum(
                trial.get("training_seconds", 0.0) for row in records for trial in row.get("trials", (row,))
            ),
            "budget_seconds_used": budget_seconds - seconds_left,
            "seconds_remaining": max(seconds_left, 0.0),
            "stop_reasons": {reason: counts[reason] for reason in STOP_REASONS},
        }
        result["budget"] = budget
        write_json(output / "selection.json", result)
        progress(output, "selected", winner["method"], budget_seconds_used=budget["budget_seconds_used"], status=status)
        write_manifest(output, state, plan.get("temporal_result"), access, protocol_receipt)

    return {
        "status": status,
        "selected_method": winner["method"],
        **({"baselines_only": True} if baselines_only else {}),
        "validation": [
            {
                "method": row["method"],
                "status": row["status"],
                "macro_mae": row.get("validation", {}).get("macro_mae"),
                **({"message": row["message"]} if "message" in row else {}),
            }
            for row in [*baselines, *records]
        ],
        "budget": budget,
        "costs": [
            {
                key: row.get(key)
                for key in (
                    "model",
                    "variant",
                    "seconds_per_epoch",
                    "actual_seconds_per_epoch",
                    "epochs",
                    "best_epoch",
                    "stop_reason",
                    "still_improving",
                )
            }
            for row in records
            if row.get("kind", "trained") == "trained"
        ],
        "next_steps": next_steps,
    }


def _candidate_inputs(train, val, variants):
    splits = {variant: (model_data(train, variant), model_data(val, variant)) for variant in variants}
    properties = {variant: forecast_properties(split[0]) for variant, split in splits.items()}
    if "full" not in properties:
        properties["full"] = forecast_properties(model_data(train, "full"))
    return splits, properties


def _time_share(seconds_left, candidates_left):
    return max(seconds_left, 0.0) / candidates_left


def _estimate_candidates(names, variants, configs, splits, properties, device, seed, cap, seconds_left):
    rows = []
    total = len(names) * len(variants)
    for name in names:
        paths = _override_paths(configs, name, variants)
        for variant in variants:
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
                config = _candidate_config(name, variant, properties, paths[variant], device)
                _measure(row, name, config, splits[variant], device, seed, cap)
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


def _inconclusive_candidates(records, args, output):
    suggestions = []
    for row in records:
        if not row["still_improving"]:
            continue
        name, variant = row["model"], row["variant"]
        destination = output.with_name(f"{output.name}-{name}-{variant}-retry")
        suffix = 2
        while destination.exists():
            destination = output.with_name(f"{output.name}-{name}-{variant}-retry-{suffix}")
            suffix += 1
        retry = ["--candidates", name, "--targets_only", "only" if variant == "targets_only" else "off"]
        retry.extend(("--output_dir", str(destination)))
        suggestions.append(
            {
                "method": row["method"],
                "message": "Comparison is inconclusive because the budget stopped training near its best epoch.",
                "command": shlex.join([*args, *retry]),
            }
        )
    return suggestions


def _feature_names(prepared, variant):
    registry = prepared["registry"]
    return registry.target_features if variant == "targets_only" else registry.feature_columns


def _override_paths(configs, name, variants):
    if configs is None:
        return dict.fromkeys(variants, ())
    common = tuple(path for suffix in ("yaml", "yml", "json") if (path := configs / f"{name}.{suffix}").is_file())
    return {
        variant: common
        + tuple(
            path for suffix in ("yaml", "yml", "json") if (path := configs / f"{name}.{variant}.{suffix}").is_file()
        )
        for variant in variants
    }


def _candidate_config(name, variant, properties, overrides, device):
    config = forecast_config(name, properties[variant])
    config.pop("data")
    config["device"] = device
    seen = set()
    supplied_patience = supplied_epochs = False
    for path in overrides:
        scope = path.stem
        if scope in seen:
            raise ValueError(f"Keep only one YAML or JSON override for {scope}.")
        seen.add(scope)
        patch = load_config(path)
        if not isinstance(patch, dict) or patch.get("task", "forecasting") != "forecasting":
            raise ValueError(f"Set {path.name} to a forecasting config mapping.")
        for section in ("model", "training"):
            options = patch.get(section, {})
            if not isinstance(options, dict):
                raise TypeError(f"Set the {section} section of {path.name} to a mapping.")
            options = dict(options)
            if section == "model" and options.get("name", name) != name:
                raise ValueError(f"Set the model name in {path.name} to {name}.")
            # A shared recommend config may describe the full input width.
            if (
                variant == "targets_only"
                and scope == name
                and options.get("n_features") == properties["full"]["n_features"]
            ):
                options.pop("n_features")
            config[section].update(options)
            supplied_patience |= section == "training" and "patience" in options
            supplied_epochs |= section == "training" and "epochs" in options
    # Backtest defaults: up to 100 epochs with early stopping after 10 epochs without validation improvement.
    if not supplied_epochs:
        config["training"]["epochs"] = DEFAULT_EPOCHS
    if not supplied_patience:
        config["training"]["patience"] = min(config["training"]["epochs"], DEFAULT_PATIENCE)
    config["training"].update(saving_path=None, model_saving_strategy=None)
    return config


def _evaluate_candidate(
    directory,
    name,
    variant,
    method,
    properties,
    overrides,
    splits,
    val,
    positions,
    device,
    seed,
    max_epochs,
    remaining,
    emit,
    tune_trials,
    tuning_space,
    selection_metric,
):
    started = monotonic()
    emit("started", method)
    logger.info(f"Backtest candidate {method} started")
    record = {"method": method, "model": name, "variant": variant, "seed": seed, "epochs": 0, "budget_stopped": False}
    record["time_share_seconds"] = getattr(remaining, "share", None)
    directory.parent.mkdir(exist_ok=True)
    staging = directory.with_name(f".{variant}.pending")
    staging.mkdir(exist_ok=True)
    config = None
    anchor_receipt = staging / "recommendation.json"
    try:
        proposed = _candidate_config(name, variant, properties, overrides, device)
        write_json(staging / "config.json", proposed)
        config = proposed
        if anchor_receipt.is_file():
            record.update(read_json(anchor_receipt))
        elif remaining() <= 0:
            record["status"] = "over_budget"
        else:
            _measure(record, name, config, splits, device, seed, max_epochs)
            if tune_trials:
                write_json(
                    anchor_receipt,
                    {
                        key: record[key]
                        for key in (
                            "max_epochs",
                            "n_parameters",
                            "seconds_per_epoch",
                            "train_seconds_per_epoch",
                            "validation_seconds_per_epoch",
                            "estimated_seconds",
                            "probe_batches",
                            "probe_seconds",
                        )
                        if key in record
                    },
                )
    except Exception as error:  # noqa: BLE001 - isolate candidate configuration and probe failures
        _record_probe_error(record, error)

    if "status" not in record:

        def fit(target, trial_config, destination, trial=None):
            _fit_candidate(
                target,
                name,
                trial_config,
                splits,
                (val, positions),
                destination,
                device,
                seed,
                max_epochs,
                remaining,
                emit,
                method,
                trial,
            )

        if tune_trials:
            config = _tune_candidate(
                record,
                config,
                tune_trials,
                tuning_space,
                name,
                splits,
                staging,
                device,
                seed,
                max_epochs,
                remaining,
                fit,
                emit,
                selection_metric,
            )
            write_json(staging / "config.json", config)
        else:
            fit(record, config, staging)
    elif tune_trials:
        record["trials"] = []

    _record_cost(record)
    record.update(elapsed_seconds=monotonic() - started, config=config)
    write_json(staging / "result.json", dict(record, artifact_hashes=artifact_hashes(staging)))
    staging.rename(directory)
    emit(
        "completed",
        method,
        status=record["status"],
        elapsed_seconds=record["elapsed_seconds"],
        message=record.get("message", "")[:300],
    )
    return record


def _measure(record, name, config, splits, device, seed, cap):
    model = build_candidate(name, config, splits[0], device, seed, cap)
    record["max_epochs"] = model.epochs
    record.update(probe_candidate(model, *splits))
    record["estimated_seconds"] = record["seconds_per_epoch"] * model.epochs


def _fit_candidate(record, name, config, splits, scoring, directory, device, seed, cap, remaining, emit, method, trial):
    if record["seconds_per_epoch"] > remaining():  # not even one epoch fits this candidate's time share
        record["status"] = "over_budget"
        return
    model = None
    train_set, val_set = splits
    val, positions = scoring
    details = {} if trial is None else {"trial": trial}

    try:
        # the candidate's time share becomes the model's own training_time_limit (whole seconds, at least one)
        limited = {**config, "training": {**config["training"], "training_time_limit": max(1, int(remaining()))}}
        model = build_candidate(name, limited, train_set, device, seed, cap)
        model._raise_on_training_error = True
        if remaining() <= 0:
            record["status"] = "over_budget"
            return
        emit("training", method, estimated_seconds=record["estimated_seconds"], **details)
        model._epoch_callback = lambda epoch: emit("epoch", method, epoch=epoch, **details)
        logger.info(f"Backtest candidate {method} training" + (f" trial {trial}" if trial is not None else ""))
        fit_started = monotonic()
        try:
            model.fit(train_set=train_set, val_set=val_set)
        finally:
            record["training_seconds"] = monotonic() - fit_started
        record["budget_stopped"] = model.training_time_exceeded
        record["epochs"] = model._epochs_completed
        record["best_epoch"] = model.best_epoch
        forecast = model.predict({"X": val_set["X"]})["forecasting"]
        table = prediction_table(positions, raw_forecasts(forecast, val))
        record["validation"] = score(table, positions, rmse=True)["metrics"]
        model.save(str(directory / "model.pypots"))
        np.save(directory / "predictions.npy", table.values, allow_pickle=False)
        record["status"] = "trained"
        if model.patience == 0:
            record["stop_reason"] = "patience"
    except Exception as error:  # noqa: BLE001 - isolate model training and prediction failures
        record["epochs"] = getattr(model, "_epochs_completed", 0)
        record.pop("validation", None)
        (directory / "model.pypots").unlink(missing_ok=True)
        (directory / "predictions.npy").unlink(missing_ok=True)
        _record_error(record, "failed", error)


def _tune_candidate(
    record, anchor, count, space, name, splits, staging, device, seed, cap, remaining, fit, emit, selection_metric
):
    from optuna.trial import TrialState

    study = study_for_seed(seed)
    space = space or default_space(anchor)
    trials = []
    for _ in range(count):
        trial = study.ask()
        directory = staging / "trials" / str(trial.number)
        if (directory / "result.json").is_file():
            row = read_candidate(directory)
            _record_cost(row)
            replay_trial(trial, space, row["params"])
            emit("trial_reused", record["method"], trial=trial.number, status=row["status"])
        else:
            row = _run_trial(trial, space, anchor, name, splits, directory, device, seed, cap, remaining, fit)
            if row["status"] == "trained":
                row["forecast_column"] = f"{record['method']}/trial-{trial.number}"
            pending = directory.with_name(f".{trial.number}.pending")
            write_json(pending / "result.json", dict(row, artifact_hashes=artifact_hashes(pending)))
            pending.rename(directory)
            emit(
                "trial_completed",
                record["method"],
                trial=trial.number,
                status=row["status"],
                message=row.get("message", "")[:300],
            )
        if row["status"] == "trained":
            study.tell(trial, row["validation"][selection_metric])
        else:
            study.tell(trial, state=TrialState.FAIL)
        trials.append(row)

    record["trials"] = trials
    trained = [trial for trial in trials if trial["status"] == "trained"]
    if not trained:
        record["status"] = "over_budget" if any(t["status"] == "over_budget" for t in trials) else "failed"
        record["message"] = "No tuning trial completed. Check trial errors or increase the budget."
        return anchor

    best = study.best_trial.number
    record["best_trial"] = best
    record.update(
        {
            key: value
            for key, value in trials[best].items()
            if key not in ("number", "params", "elapsed_seconds", "forecast_column")
        }
    )
    record["budget_stopped"] = any(trial["budget_stopped"] for trial in trials)
    winner = staging / "trials" / str(best)
    for filename in ("model.pypots", "predictions.npy"):
        shutil.copyfile(winner / filename, staging / filename)
    return read_json(winner / "config.json")


def _run_trial(trial, space, anchor, name, splits, directory, device, seed, cap, remaining, fit):
    pending = directory.with_name(f".{trial.number}.pending")
    if pending.is_dir():
        shutil.rmtree(pending)
    pending.mkdir(parents=True)
    row = {"number": trial.number, "epochs": 0, "budget_stopped": False}
    started = monotonic()
    if remaining() <= 0:
        row["status"] = "over_budget"
    else:
        try:
            config = trial_config(trial, space, anchor)
            write_json(pending / "config.json", config)
            _measure(row, name, config, splits, device, seed, cap)
        except Exception as error:  # noqa: BLE001 - one trial cannot abort the sweep
            _record_error(row, "invalid_config", error)
        else:
            fit(row, config, pending, trial.number)
    _record_cost(row)
    row.update(params=trial.params, elapsed_seconds=monotonic() - started)
    return row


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


def _next_steps(available, tried, variants, properties, splits, device, seed, max_epochs, remaining):
    eligible = []
    for name in available:
        if name in tried or name in ("GPT4TS", "MOMENT", "TimeLLM"):
            continue
        for variant in variants:
            if remaining() <= 0:
                break
            train_set = splits[variant][0]
            try:
                config = forecast_config(name, properties[variant])
                model = build_candidate(name, config, train_set, device, seed, max_epochs)
                cost = probe_candidate(model, *splits[variant])
            except Exception as error:  # noqa: BLE001 - untried suggestions require a successful probe
                logger.debug(f"Skipping untried suggestion {name}/{variant}: {error}")
                continue
            eligible.append(
                {
                    "method": f"{name}/{variant}",
                    "estimated_seconds": cost["seconds_per_epoch"] * model.epochs,
                }
            )
            del model
    return {
        "untried_eligible_models": sorted(eligible, key=lambda row: row["estimated_seconds"]),
        "tuning": "Use --tune_trials 10 in a new --output_dir to optimize validation macro MAE.",
        "budget": "Increase --budget_seconds in a new run to try higher-cost configurations.",
    }
