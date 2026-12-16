"""Fit validation candidates and publish completed candidate artifacts."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from time import monotonic

import numpy as np
from ai4ts.evaluation.receipts import artifact_hashes, read_json, write_json
from ai4ts.evaluation.scoring import raw_forecasts, score
from ai4ts.evaluation.tables import prediction_table

from ...utils.logging import logger
from .budget import _record_cost, _record_error, _record_probe_error
from .candidates import build_candidate
from .configuration import _candidate_config
from .tuning import _tune_candidate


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
    *,
    clock,
    measure,
    build,
    scheduled=False,
):
    started = clock()
    if remaining() > 0:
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
        proposed = _candidate_config(name, variant, properties, overrides, device, scheduled=scheduled)
        write_json(staging / "config.json", proposed)
        config = proposed
        if anchor_receipt.is_file():
            record.update(read_json(anchor_receipt))
        elif remaining() <= 0:
            record["status"] = "over_budget"
        else:
            measure(record, name, config, splits, device, seed, max_epochs)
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
                clock=clock,
                build=build,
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
                clock=clock,
                measure=measure,
            )
            write_json(staging / "config.json", config)
        else:
            fit(record, config, staging)
    elif tune_trials:
        record["trials"] = []

    _record_cost(record)
    record.update(elapsed_seconds=clock() - started, config=config)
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


def _fit_candidate(
    record,
    name,
    config,
    splits,
    scoring,
    directory,
    device,
    seed,
    cap,
    remaining,
    emit,
    method,
    trial,
    *,
    clock=monotonic,
    build=build_candidate,
):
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
        model = build(name, limited, train_set, device, seed, cap)
        model._backtest_budget_remaining = remaining
        model._raise_on_training_error = True
        if remaining() <= 0:
            record["status"] = "over_budget"
            return
        emit("training", method, estimated_seconds=record["estimated_seconds"], **details)
        if remaining() <= 0:
            record["status"] = "over_budget"
            return
        model._epoch_callback = lambda epoch: emit("epoch", method, epoch=epoch, **details)
        logger.info(f"Backtest candidate {method} training" + (f" trial {trial}" if trial is not None else ""))
        fit_started = clock()
        try:
            model.fit(train_set=train_set, val_set=val_set)
        finally:
            record["training_seconds"] = clock() - fit_started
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
