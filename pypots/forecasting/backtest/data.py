"""Prepare plan-bound forecast windows and score aligned validation predictions."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pandas as pd
from ai4ts.data_protocols.forecast_inputs import categorical_columns
from ai4ts.data_protocols.pipeline import _read_source, prepare_for_pypots
from ai4ts.data_protocols.preprocessing import transform_targets


def prepare_validation(source_path, plan):
    """Prepare all three roles, exposing only train and validation to selection."""
    params = plan["parameters"]
    kwargs = {
        "csv_path": source_path,
        "task": "forecasting",
        "preprocessing": "standard-v1",
        "missing_rate": params["missing_rate"],
        "seed": params["seed"],
        "ingestion_plan": plan,
    }
    train = prepare_for_pypots(set_type="train", **kwargs)
    kwargs.update(task_state=train["task_state"], scaler_state=train["scaler_state"])
    val = prepare_for_pypots(set_type="val", **kwargs)
    prepare_for_pypots(set_type="test", **kwargs)

    raw, _ = _read_source(
        source_path,
        "forecasting",
        plan["roles"],
        params["allow_irregular"],
        categorical_columns(train["task_state"].get("covariates")),
    )
    columns = [name for name in (plan["roles"]["sample_id_col"], plan["roles"]["timestamp_col"]) if name]
    rows = plan["split"]["rows"]
    available = raw.loc[raw.index.isin(rows["train"] + rows["val"]), columns + params["targets"]]
    return train, val, available


def model_data(prepared, variant):
    """Use natural gaps and choose target-only channels by registry name."""
    inputs = prepared["X_ori"]
    registry = prepared["registry"]
    if variant == "targets_only":
        inputs = inputs[..., [registry.feature_columns.index(name) for name in registry.target_features]]
    truth = prepared["X_pred"]
    valid = prepared["X_pred_valid_mask"]
    if not valid.all():
        truth = np.where(valid, truth, np.nan)
    return {"X": inputs, "X_pred": truth}


def seasonal_period(plan, value):
    """Resolve a period in observation steps from the plan's regular cadence."""
    cadence = {entity["regular_step_seconds"] for entity in plan["sampling"]}
    step = cadence.pop() if plan["time_basis"] == "regular_timestamp" and len(cadence) == 1 else None
    if value is None:
        if step is None or 86400 % step:
            raise ValueError("Set --seasonal_period to a positive number of observation steps for this plan.")
        return {"steps": int(86400 / step), "source": "default", "value": "24h"}
    if value.isdecimal() and int(value) > 0:
        steps = int(value)
    else:
        try:
            multiple = pd.Timedelta(value).total_seconds() / step if step else 0
        except (ValueError, OverflowError) as error:
            raise ValueError("Use --seasonal_period 24h or a positive number of observation steps.") from error
        if multiple <= 0 or not multiple.is_integer():
            raise ValueError(
                "Set --seasonal_period to a positive number of observation steps or an exact multiple "
                "of the plan's regular interval."
            )
        steps = int(multiple)
    return {"steps": steps, "source": "user", "value": value}


def validation_baselines(raw, val, train_rows, period):
    """Collect raw truth and both baseline forecasts on registry-aligned positions."""
    registry = val["registry"]
    targets = registry.target_features
    id_col, time_col = (registry.column_roles[key] for key in ("sample_id_col", "timestamp_col"))
    groups = raw.groupby(id_col, sort=False) if id_col else [(0, raw)]
    rows = {}
    values = {}
    last_valid = {}
    means = {}
    for entity, group in groups:
        rows[entity] = dict(zip(group.index, range(len(group))))
        series = group[targets].to_numpy(dtype=np.float64)
        values[entity] = series
        last_valid[entity] = np.maximum.accumulate(
            np.where(np.isfinite(series), np.arange(len(series))[:, None], -1), axis=0
        )
        train = series[group.index.isin(train_rows)]
        count = np.isfinite(train).sum(axis=0)
        means[entity] = np.divide(np.nansum(train, axis=0), count, out=np.full(len(targets), np.nan), where=count > 0)

    offsets = np.array(
        [max(h - period * ((h + period - 1) // period), -len(raw)) for h in range(1, registry.n_pred_steps + 1)]
    )
    columns = np.arange(len(targets))
    shape = val["X_pred"].shape
    persistence, seasonal = np.full(shape, np.nan), np.full(shape, np.nan)
    persistence_fallback = np.zeros(shape, dtype=bool)
    seasonal_fallback = np.zeros(shape, dtype=bool)
    truth = np.full(shape, np.nan)
    metadata = []
    for entry in registry.entries:
        entity, index = entry.original_sample_id, entry.window_id
        origin_row = entry.row_indices[-1]
        origin = rows[entity][origin_row]
        if origin != entry.forecast_origin:
            raise ValueError("Validation history includes excluded rows. Regenerate a chronological AI4TS split.")
        positions = last_valid[entity][origin]
        persistence[index] = np.where(positions >= 0, values[entity][positions, columns], means[entity])
        persistence_fallback[index] = positions < 0
        positions = origin + offsets
        observed = values[entity][np.maximum(positions, 0)]
        available = (positions[:, None] >= 0) & np.isfinite(observed)
        seasonal[index] = np.where(available, observed, persistence[index])
        seasonal_fallback[index] = ~available
        target_rows = entry.target_row_indices
        truth[index, : len(target_rows)] = raw.loc[target_rows, targets].to_numpy()
        origin_time = raw.at[origin_row, time_col] if time_col else None
        for h, target_row in enumerate(target_rows, 1):
            target_time = raw.at[target_row, time_col] if time_col else None
            for target in targets:
                metadata.append((entity, origin_row, target_row, origin_time, target_time, h, target))

    mask = np.isfinite(truth) & np.isfinite(val["X_pred"]) & val["X_pred_valid_mask"]
    if not mask.any():
        raise ValueError("No scorable validation targets. Generate a plan with observed validation truth.")
    if not np.isfinite(persistence[mask]).all():
        raise ValueError(
            "Persistence has no observed history or finite entity training mean at a scorable position. "
            "Use a split and target with observed training history for every validation entity."
        )
    if len(metadata) != truth.size:
        raise ValueError("Validation contains unknown future rows. Generate a plan with complete validation windows.")
    frame = pd.DataFrame.from_records(
        metadata, columns=["entity", "origin_row", "target_row", "origin_time", "target_time", "horizon", "target"]
    )
    if time_col:
        origin = pd.to_datetime(frame["origin_time"], format="mixed", utc=True)
        target = pd.to_datetime(frame["target_time"], format="mixed", utc=True)
        frame["horizon_seconds"] = (target - origin).dt.total_seconds()
    frame["truth"] = np.where(mask, truth, np.nan).ravel()
    forecasts = {"persistence": persistence, "seasonal_naive": seasonal}
    fallbacks = {"persistence": persistence_fallback, "seasonal_naive": seasonal_fallback}
    return frame, truth, mask, forecasts, fallbacks


def validation_metrics(prediction, truth, mask, registry):
    """Score raw-unit MAE over valid targets, equally weighting entities."""
    if prediction.shape != truth.shape or not np.isfinite(prediction[mask]).all():
        raise ValueError("Forecasts must match validation target shape and be finite at every scorable position.")
    errors = np.abs(prediction - truth)
    groups = {}
    for entry in registry.entries:
        groups.setdefault(str(entry.original_sample_id), []).append(entry.window_id)

    def summarize(values):
        return {"mae": float(values.mean()) if values.size else None, "scored_positions": int(values.size)}

    entities = {entity: summarize(errors[indices][mask[indices]]) for entity, indices in groups.items()}
    macro = [row["mae"] for row in entities.values() if row["scored_positions"]]
    return {
        "macro_mae": float(np.mean(macro)),
        "micro_mae": float(errors[mask].mean()),
        "per_entity": entities,
        "per_horizon": {str(h + 1): summarize(errors[:, h, :][mask[:, h, :]]) for h in range(registry.n_pred_steps)},
    }


def raw_forecasts(predictions, prepared):
    """Apply the same inverse target transform as forecast evaluation."""
    return transform_targets(predictions, prepared["scaler_state"], prepared["registry"].target_features, inverse=True)
