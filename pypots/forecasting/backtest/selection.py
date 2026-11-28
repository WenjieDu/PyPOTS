"""Run and resume validation-based forecasting selection."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math
import shutil
from time import monotonic

import numpy as np
from ai4ts.data_protocols.ingestion import validate_ingestion_plan
from ai4ts.data_protocols.registry import file_sha256

from ...cli.utils import list_available_models, load_config
from ...utils.logging import logger
from .artifacts import (
    artifact_hashes,
    check_previous_manifest,
    lock_run,
    progress,
    read_candidate,
    read_json,
    recorded_budget,
    versions,
    write_json,
    write_manifest,
    write_text,
)
from .candidates import (
    IneligibleCandidate,
    build_candidate,
    forecast_config,
    forecast_properties,
    forecasting_device,
    probe_candidate,
)
from .data import (
    model_data,
    prepare_validation,
    raw_forecasts,
    seasonal_period,
    validation_baselines,
    validation_metrics,
)


def select(
    *,
    source,
    plan_path,
    candidates,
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
):
    """Compare forecasting methods on validation and save a source-bound choice."""
    started = monotonic()
    if not math.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("Set --budget_seconds to a finite positive duration.")
    device = forecasting_device(device)
    plan = read_json(plan_path)
    try:
        validate_ingestion_plan(plan, source)
        if plan["request"]["task"] != "forecasting":
            raise ValueError("select needs a forecasting plan.")
        if plan["version"] == 2:
            from ...model_profiles import check_model_context

            check_model_context(plan["time_selection"])
        period = seasonal_period(plan, period)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{error} Supply a ready AI4TS forecasting plan for --input and check --seasonal_period."
        ) from error

    available = list_available_models("forecasting")["forecasting"]
    names = [name.strip() for name in candidates.split(",")]
    if len(names) != len(set(names)) or any(name not in available for name in names):
        raise ValueError("Use unique --candidates names from pypots-cli model list --task forecasting.")
    has_covariates = plan["preview"]["train"]["X_shape"][-1] != len(plan["parameters"]["targets"])
    variants = ["full"]
    if targets_only == "on" or (targets_only == "auto" and has_covariates):
        variants.append("targets_only")

    identity = {
        "source_sha256": plan["source"]["sha256"],
        "plan_sha256": file_sha256(plan_path),
        "versions": versions(),
        "device": device,
        "seed": seed,
        "variants": variants,
        "seasonal_period": period,
        "budget_seconds": budget_seconds,
        "max_epochs": max_epochs,
    }
    with lock_run(output, resume) as state_path:
        state = read_json(state_path) if resume else {"identity": identity, "candidates": {}, "commands": []}
        if state["identity"] != identity:
            raise ValueError(
                "Run inputs or execution settings changed. Use the original settings or a new --output_dir."
            )
        names = list(dict.fromkeys([*state["candidates"], *names]))
        paths = {name: _override_paths(configs, name, variants) for name in names}
        for name, options in paths.items():
            hashes = {variant: {path.name: file_sha256(path) for path in files} for variant, files in options.items()}
            if name in state["candidates"] and hashes != state["candidates"][name]:
                raise ValueError(
                    f"{name} configuration changed. Restore the original configs or use a new --output_dir."
                )
            state["candidates"][name] = hashes
        check_previous_manifest(output)
        previously_spent = recorded_budget(output)

        def remaining():
            return budget_seconds - previously_spent - (monotonic() - started)

        def emit(event, method, **details):
            progress(output, event, method, budget_seconds_used=budget_seconds - remaining(), **details)

        state["commands"].append(list(command))
        write_json(state_path, state)
        (output / "manifest.json").unlink(missing_ok=True)
        (output / "candidates").mkdir(exist_ok=True)
        for pending in (output / "candidates").glob("*/.*.pending"):
            shutil.rmtree(pending)

        train, val, raw = prepare_validation(source, plan)
        registry = val["registry"]
        frame, truth, mask, forecasts, fallbacks = validation_baselines(
            raw, val, plan["split"]["rows"]["train"], period["steps"]
        )
        baselines = []
        for method, prediction in forecasts.items():
            frame[method] = prediction.ravel()
            baselines.append(
                {
                    "method": method,
                    "status": "evaluated",
                    "n_parameters": 0,
                    "fallback_count": int(fallbacks[method].sum()),
                    "scored_fallback_count": int((fallbacks[method] & mask).sum()),
                    "validation": validation_metrics(prediction, truth, mask, registry),
                }
            )

        splits = {variant: (model_data(train, variant), model_data(val, variant)) for variant in variants}
        properties = {variant: forecast_properties(splits[variant][0]) for variant in variants}
        records = []
        for name in names:
            for variant in variants:
                directory = output / "candidates" / name / variant
                method = f"{name}/{variant}"
                if (directory / "result.json").is_file():
                    record = read_candidate(directory)
                    emit("reused", method, status=record["status"])
                else:
                    record = _evaluate_candidate(
                        directory,
                        name,
                        variant,
                        method,
                        properties,
                        paths[name][variant],
                        splits[variant],
                        val,
                        truth,
                        mask,
                        device,
                        seed,
                        max_epochs,
                        remaining,
                        emit,
                    )
                records.append(record)
                if record["status"] == "trained":
                    frame[method] = np.load(directory / "predictions.npy", allow_pickle=False).ravel()

        trained = [record for record in records if record["status"] == "trained"]
        winner = min(
            [*baselines, *trained],
            key=lambda record: (record["validation"]["macro_mae"], record["n_parameters"]),
        )
        status = "baseline_selected" if winner in baselines else "model_selected"
        next_steps = (
            _next_steps(available, names, variants, properties, splits, device, seed, max_epochs, remaining)
            if status == "baseline_selected"
            else {}
        )
        result = {
            "status": status,
            "selected_method": winner["method"],
            "protocol": {
                "phase": "select",
                "task": "forecasting",
                "evaluation_role": "val",
                "preprocessing": "standard-v1",
                "selection_metric": "macro_mae",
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
                "seed": seed,
                "device": device,
            },
            "baselines": baselines,
            "candidates": records,
            "next_steps": next_steps,
        }
        write_text(output / "val_forecasts.csv", frame.to_csv(index=False))
        write_json(output / "selection.json", result)
        emit("selected", winner["method"], status=status)
        write_manifest(output, state, plan.get("temporal_result"))

    return {
        "status": status,
        "selected_method": winner["method"],
        "validation": [
            {
                "method": row["method"],
                "status": row["status"],
                "macro_mae": row.get("validation", {}).get("macro_mae"),
                **({"message": row["message"]} if "message" in row else {}),
            }
            for row in [*baselines, *records]
        ],
        "next_steps": next_steps,
    }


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
    supplied_patience = False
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
    epochs, patience = config["training"].get("epochs"), config["training"].get("patience")
    if not supplied_patience and type(epochs) is int and patience is not None:
        config["training"]["patience"] = min(epochs, patience)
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
    truth,
    mask,
    device,
    seed,
    max_epochs,
    remaining,
    emit,
):
    started = monotonic()
    emit("started", method)
    logger.info(f"Backtest candidate {method} started")
    train_set, val_set = splits
    record = {"method": method, "model": name, "variant": variant, "seed": seed, "epochs": 0}
    directory.parent.mkdir(exist_ok=True)
    staging = directory.with_name(f".{variant}.pending")
    staging.mkdir()
    config, model = None, None
    try:
        proposed = _candidate_config(name, variant, properties, overrides, device)
        write_json(staging / "config.json", proposed)
        config = proposed
        model = build_candidate(name, config, train_set, device, seed, max_epochs)
        record["max_epochs"] = model.epochs
        record.update(probe_candidate(model, train_set))
    except Exception as error:  # noqa: BLE001 - isolate candidate configuration and probe failures
        _record_error(record, "ineligible" if isinstance(error, IneligibleCandidate) else "invalid_config", error)
    else:
        estimate = record["seconds_per_epoch"] * model.epochs
        record["estimated_seconds"] = estimate
        if estimate > remaining():
            record["status"] = "over_budget"
        else:
            del model
            model = None
            try:
                model = build_candidate(name, config, train_set, device, seed, max_epochs)
                model._raise_on_training_error = True
                emit("training", method, estimated_seconds=estimate)
                logger.info(f"Backtest candidate {method} training")
                model.fit(train_set=train_set, val_set=val_set)
                record["epochs"] = model._epochs_completed
                record["best_epoch"] = model.best_epoch
                standardized = model.predict({"X": val_set["X"]})["forecasting"]
                prediction = raw_forecasts(standardized, val)
                record["validation"] = validation_metrics(prediction, truth, mask, val["registry"])
                model.save(str(staging / "model.pypots"))
                np.save(staging / "predictions.npy", prediction, allow_pickle=False)
                record["status"] = "trained"
            except Exception as error:  # noqa: BLE001 - isolate model training and prediction failures
                record["epochs"] = getattr(model, "_epochs_completed", 0)
                record.pop("validation", None)
                (staging / "model.pypots").unlink(missing_ok=True)
                (staging / "predictions.npy").unlink(missing_ok=True)
                _record_error(record, "failed", error)
    record.update(elapsed_seconds=monotonic() - started, config=config)
    write_json(staging / "result.json", dict(record, artifact_hashes=artifact_hashes(staging)))
    staging.rename(directory)
    emit("completed", method, status=record["status"], elapsed_seconds=record["elapsed_seconds"])
    return record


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
                cost = probe_candidate(model, train_set)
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
        "tuning": "--tune_trials is not implemented yet.",
        "budget": "Increase --budget_seconds in a new run to try higher-cost configurations.",
    }
