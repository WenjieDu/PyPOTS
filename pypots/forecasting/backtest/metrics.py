"""Raw-unit forecasting scores and paired moving-block bootstrap."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math

import numpy as np
import pandas as pd

from .data import fallback_counts, validation_metrics


def block_steps(plan, value):
    """Convert a duration into a number of consecutive registry origins."""
    if value.isdecimal() and int(value) > 0:
        return int(value)
    cadence = {item["regular_step_seconds"] for item in plan["sampling"]}
    step = next(iter(cadence)) if len(cadence) == 1 else None
    if plan["time_basis"] != "regular_timestamp" or not step:
        raise ValueError("Use --block with a positive number of origins for an observation-index plan.")
    try:
        origins = pd.Timedelta(value).total_seconds() / (step * plan["parameters"].get("window_stride", 1))
    except (ValueError, OverflowError) as error:
        raise ValueError("Use --block with a positive duration such as 7d, or a number of origins.") from error
    if not math.isfinite(origins) or origins <= 0:
        raise ValueError("Use --block with a positive duration or number of origins.")
    return math.ceil(origins)


def bootstrap_comparisons(predictions, selected, baselines, truth, mask, registry, count, block, seed):
    """Pair all methods on sampled contiguous origin blocks within each entity."""
    errors = {name: np.abs(predictions[name] - truth) for name in {*baselines, selected}}
    groups = {}
    for entry in registry.entries:
        groups.setdefault(entry.original_sample_id, []).append(entry.window_id)

    rng = np.random.default_rng(seed)
    total = {name: np.zeros(count) for name in baselines}
    valid_entities = np.zeros(count, dtype=int)
    for indices in groups.values():
        valid = mask[indices]
        positions = valid.sum(axis=(1, 2))
        if not positions.any():
            continue
        length = len(indices)
        width = min(block, length)
        starts = rng.integers(0, length - width + 1, size=(count, math.ceil(length / width)))
        sample = (starts[..., None] + np.arange(width)).reshape(count, -1)[:, :length]
        sampled_count = positions[sample].sum(axis=1)
        valid_entities += sampled_count > 0
        for name in baselines:
            difference = np.where(valid, errors[selected][indices] - errors[name][indices], 0).sum(axis=(1, 2))
            sampled_sum = difference[sample].sum(axis=1)
            total[name] += np.divide(sampled_sum, sampled_count, out=np.zeros(count), where=sampled_count > 0)

    result = {}
    for name in baselines:
        valid = valid_entities > 0
        differences = total[name][valid] / valid_entities[valid]
        interval = np.percentile(differences, [2.5, 97.5]).tolist() if differences.size else None
        result[name] = {"interval_95": interval, "valid_replicates": int(differences.size)}
    return result


def test_report(
    predictions,
    selected,
    baselines,
    raw,
    train_rows,
    truth,
    mask,
    registry,
    fallbacks,
    bootstrap,
    failures,
    selected_candidate=None,
):
    """Score all frozen point forecasts and keep comparison candidates separate."""
    training = raw.loc[raw.index.isin(train_rows), registry.target_features]
    nonnegative = (training.notna().any() & ~training.lt(0).any()).to_numpy()
    reports = {}
    for method, forecast in predictions.items():
        sign_values = forecast[..., nonnegative]
        finite = np.isfinite(sign_values)
        reports[method] = {
            "metrics": validation_metrics(forecast, truth, mask, registry, rmse=True),
            "negative_forecast_share": float((sign_values[finite] < 0).mean()) if finite.any() else None,
        }
        if method in baselines:
            reports[method].update(fallback_counts(method, fallbacks, mask))
    if selected_candidate is not None:
        reports[selected].update(
            {key: selected_candidate[key] for key in ("stop_reason", "still_improving") if key in selected_candidate}
        )
    picked = reports[selected]["metrics"]
    intervals = bootstrap_comparisons(
        predictions,
        selected,
        baselines,
        truth,
        mask,
        registry,
        bootstrap["replicates"],
        bootstrap["block_origins"],
        bootstrap["seed"],
    )
    comparison = {}
    for name in baselines:
        reference = reports[name]["metrics"]
        comparison[name] = {
            "skill": {
                key: 1 - picked[key] / reference[key] if reference[key] else None
                for key in ("macro_mae", "micro_mae", "macro_rmse", "micro_rmse")
            },
            "macro_mae_difference": picked["macro_mae"] - reference["macro_mae"],
            "bootstrap": intervals[name],
        }
    return {
        "status": "completed",
        "selected_method": selected,
        "selected": reports[selected],
        "baselines": {name: reports[name] for name in baselines},
        "non_selected_candidates": {
            **{name: result for name, result in reports.items() if name != selected and name not in baselines},
            **failures,
        },
        "nonnegative_training_targets": [
            target for target, eligible in zip(registry.target_features, nonnegative, strict=True) if eligible
        ],
        "bootstrap": bootstrap,
        "comparison": comparison,
    }
