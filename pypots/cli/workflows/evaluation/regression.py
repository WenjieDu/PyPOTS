"""Score imputation and forecasting predictions with masks and feature units."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pypots.utils.refusals import refusal


def imputation_scoring_mask(gt_data):
    """Validate and return artificial holdout positions, including legacy masks.

    Parameters
    ----------
    gt_data : dict
        Original targets, optional masked inputs, indicating and validity masks.

    Returns
    -------
    numpy.ndarray
        Boolean array selecting nonempty, finite, valid scoring targets.
    """
    import numpy as np

    target = np.asarray(gt_data["X_ori"])
    valid = np.asarray(gt_data.get("valid_mask", np.ones_like(target)))
    if valid.shape != target.shape or not np.isin(valid, [0, 1]).all():
        raise ValueError("Invalid validity mask shape or values")
    if "X" in gt_data:
        inputs = np.asarray(gt_data["X"])
        if inputs.shape != target.shape:
            raise ValueError("Input and target shapes differ")
        eligible = np.isfinite(target) & np.isnan(inputs) & valid.astype(bool)
    else:
        eligible = np.isfinite(target) & valid.astype(bool)
    if "indicating_mask" in gt_data:
        mask = np.asarray(gt_data["indicating_mask"])
        if mask.shape != target.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("Invalid indicating mask shape or values")
        mask = mask.astype(bool)
        if (mask & ~eligible).any():
            raise ValueError("Scoring mask includes natural missingness, observed inputs or padding")
    else:
        mask = eligible
    if not mask.any():
        raise refusal(
            ValueError(
                "No valid artificially masked positions to evaluate. Use the prepared held-out imputation H5 as --ground_truth."
            ),
            "EVALUATION_TRUTH_MISSING",
            variant="recover",
            message="No valid artificially masked positions to evaluate.",
            details={"field": "X_ori", "task": "imputation"},
        )
    return mask


def evaluate_imputation_forecasting(task, pred_data, gt_data, metrics_to_compute):
    """Evaluate imputation or forecasting predictions."""
    import numpy as np
    import torch

    from ....nn.functional import calc_mae, calc_mre, calc_mse, calc_rmse
    from ....utils.logging import logger

    if task == "forecasting":
        return evaluate_forecasting(pred_data, gt_data, metrics_to_compute)

    if task == "imputation":
        mask = imputation_scoring_mask(gt_data)
        values = np.asarray(pred_data["imputation"])
        target = np.asarray(gt_data["X_ori"])
        if values.shape != target.shape:
            raise ValueError("Prediction and target shapes differ")
        if not np.isfinite(values[mask]).all():
            raise ValueError("Non-finite prediction at a scored position")
        logger.info(f"Evaluating {int(mask.sum())} valid positions; natural missingness and padding excluded.")
        predictions = torch.from_numpy(np.asarray(values[mask], dtype=np.float64))
        targets = torch.from_numpy(np.asarray(target[mask], dtype=np.float64))
        funcs = {"mse": calc_mse, "mae": calc_mae, "rmse": calc_rmse, "mre": calc_mre}
        scores = {name: float(funcs[name](predictions, targets)) for name in metrics_to_compute}
        if not all(np.isfinite(value) for value in scores.values()):
            raise ValueError("Non-finite metric; check feature scale and predictions")
        if "scaler_state" in gt_data:
            from ai4ts.data_protocols.preparation.scaling import transform_values, validate_scaler

            state = validate_scaler(gt_data["scaler_state"])
            raw_values = transform_values(values, state, inverse=True)
            raw_target = transform_values(target, state, inverse=True)

            def errors(predicted, original, selected):
                difference = predicted[selected] - original[selected]
                mae, mse = float(np.abs(difference).mean()), float(np.square(difference).mean())
                if not np.isfinite([mae, mse]).all():
                    raise ValueError("Non-finite metric after inverse scaling")
                return {"mae": mae, "mse": mse, "rmse": float(np.sqrt(mse))}

            scores = dict(
                scores,
                standardized=dict(scores),
                raw=errors(raw_values, raw_target, mask),
                scored_positions=int(mask.sum()),
                scale="standardized",
                per_feature=[],
            )
            for index, column in enumerate(state["feature_columns"]):
                selected = mask[..., index]
                scores["per_feature"].append(
                    {
                        "feature": column,
                        "unit": "unknown",
                        "scored_positions": int(selected.sum()),
                        "standardized": (
                            errors(values[..., index], target[..., index], selected) if selected.any() else None
                        ),
                        "raw": (
                            errors(raw_values[..., index], raw_target[..., index], selected) if selected.any() else None
                        ),
                    }
                )
        describe_regression_units(scores, gt_data, "per_feature", mask, values, target)
        return scores

    raise ValueError(f"Not a regression task: {task}")


def evaluate_forecasting(pred_data, gt_data, metrics_to_compute):
    """Score known future targets, independently of historical input masking."""
    import numpy as np

    if "X_pred" not in gt_data:
        raise ValueError(
            "Forecast evaluation requires future X_pred; historical X_ori is not a target. "
            "Set --ground_truth to the forecasting H5 used as --test_set in pypots-cli predict."
        )
    values, target = np.asarray(pred_data["forecasting"]), np.asarray(gt_data["X_pred"])
    if values.shape != target.shape or target.ndim != 3 or any(n == 0 for n in target.shape):
        raise ValueError("Forecast prediction/future target shapes differ or are empty")
    valid = np.asarray(gt_data.get("X_pred_valid_mask", np.ones_like(target)))
    if valid.shape != target.shape or not np.isin(valid, [0, 1]).all() or np.isinf(target).any():
        raise ValueError("Invalid future validity mask or target values")
    mask = np.isfinite(target) & valid.astype(bool)
    if not mask.any():
        return dict.fromkeys(metrics_to_compute) | {
            "status": "not_evaluated",
            "reason": "No known valid future truth",
            "scored_positions": 0,
        }
    if not np.isfinite(values[mask]).all():
        raise ValueError("Non-finite forecast at a scored position")

    def errors(predicted, truth, selected):
        difference = np.asarray(predicted[selected], dtype=np.float64) - truth[selected]
        mse = float(np.square(difference).mean())
        scores = {"mae": float(np.abs(difference).mean()), "mse": mse, "rmse": float(np.sqrt(mse))}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("Non-finite forecast metric")
        return scores

    scores = errors(values, target, mask)
    if "mre" in metrics_to_compute:
        scores["mre"] = float(np.abs(values[mask] - target[mask]).sum() / (np.abs(target[mask]).sum() + 1e-12))
    result = {name: scores[name] for name in metrics_to_compute}
    result.update(status="evaluated", scored_positions=int(mask.sum()))
    if "scaler_state" in gt_data:
        from ai4ts.data_protocols.preparation.scaling import transform_targets

        columns = gt_data.get("target_features")
        raw = transform_targets(values, gt_data["scaler_state"], columns, inverse=True)
        raw_target = transform_targets(target, gt_data["scaler_state"], columns, inverse=True)
        result.update(scale="standardized", standardized=dict(scores), raw=errors(raw, raw_target, mask), per_target=[])
        for i, column in enumerate(columns):
            selected = mask[..., i]
            result["per_target"].append(
                {
                    "feature": column,
                    "unit": "unknown",
                    "scored_positions": int(selected.sum()),
                    "standardized": errors(values[..., i], target[..., i], selected) if selected.any() else None,
                    "raw": errors(raw[..., i], raw_target[..., i], selected) if selected.any() else None,
                }
            )
    describe_regression_units(result, gt_data, "per_target", mask, values, target)
    return result


def describe_regression_units(result, data, group, mask, values, target):
    """Describe metric units without changing existing numerical results."""
    import numpy as np

    semantics = data.get("feature_semantics")
    if semantics is None:
        return
    columns = data.get("target_features") if group == "per_target" else semantics["feature_columns"]
    if group not in result:
        result[group] = []
        for i, column in enumerate(columns):
            selected = mask[..., i]
            error = values[..., i][selected] - target[..., i][selected]
            mse = float(np.square(error).mean()) if selected.any() else None
            result[group].append(
                {
                    "feature": column,
                    "scored_positions": int(selected.sum()),
                    "raw": {"mae": float(np.abs(error).mean()), "mse": mse, "rmse": float(np.sqrt(mse))}
                    if selected.any()
                    else None,
                }
            )
    for item in result[group]:
        unit = semantics["units"][item["feature"]]
        item["unit"] = unit
        item["metric_units"] = {
            "raw": {"mae": unit, "rmse": unit, "mse": "unknown" if unit == "unknown" else f"({unit})^2"},
            **({"standardized": "dimensionless"} if "scaler_state" in data else {}),
        }
    distinct = {semantics["units"][c] for c in columns}
    result["raw_aggregate_unit"] = next(iter(distinct)) if len(distinct) == 1 else "mixed; no common physical unit"
    aggregate = result["raw_aggregate_unit"]
    result["raw_metric_units"] = {
        "mae": aggregate,
        "rmse": aggregate,
        "mse": f"({aggregate})^2" if len(distinct) == 1 and aggregate != "unknown" else aggregate,
    }
    result["feature_semantics"] = semantics
    if "scaler_state" in data:
        result["standardized_unit"] = "dimensionless"
