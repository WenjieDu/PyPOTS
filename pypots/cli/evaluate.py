"""
CLI command to evaluate model predictions against ground truth.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os

import click

TASK_CHOICES = ["imputation", "classification", "forecasting", "anomaly_detection", "clustering"]

TASK_METRICS = {
    "imputation": ["mse", "mae", "rmse", "mre"],
    "forecasting": ["mse", "mae", "rmse", "mre"],
    "classification": [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "macro_f1",
        "support",
        "confusion_matrix",
    ],
    "anomaly_detection": ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"],
    "clustering": ["rand_index", "adjusted_rand_index", "nmi", "cluster_purity"],
}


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
        raise ValueError("No valid artificially masked positions to evaluate")
    return mask


def load_imputation_ground_truth(path):
    """Load evaluation arrays and verify an optional numeric transform binding."""
    import h5py
    from ..data.saving.h5 import load_dict_from_h5

    data = load_dict_from_h5(str(path))
    with h5py.File(path) as handle:
        binding = json.loads(handle.attrs.get("pypots_binding", "{}"))
        if "feature_semantics" in handle.attrs or "feature_semantics_sha256" in binding:
            from ai4ts.data_protocols.semantics import validate_semantic_binding

            semantics = json.loads(handle.attrs.get("feature_semantics", "null"))
            if semantics is None or not binding.get("feature_semantics_sha256"):
                raise ValueError("Incomplete feature semantics/input binding")
            data["feature_semantics"] = validate_semantic_binding(
                semantics, binding["feature_semantics_sha256"], binding.get("feature_columns"),
                binding.get("source_sha256"),
            )
        if binding.get("preprocessing"):
            from ai4ts.data_protocols.preprocessing import state_sha256, validate_scaler

            state = json.loads(handle.attrs.get("scaler_state", "null"))
            validate_scaler(state, binding.get("feature_columns"))
            if state_sha256(state) != binding.get("scaler_sha256"):
                raise ValueError("Scaler/input binding mismatch")
            data["scaler_state"] = state
        if binding.get("task_state_sha256"):
            from ai4ts.data_protocols.preprocessing import state_sha256
            from ai4ts.data_protocols.task_data import validate_task_state

            state = json.loads(handle.attrs.get("task_state", "null"))
            validate_task_state(state, binding.get("task"))
            if (
                state_sha256(state) != binding["task_state_sha256"]
                or state["roles"]["feature_cols"] != binding.get("feature_columns")
                or state.get("scaler_state") != data.get("scaler_state")
            ):
                raise ValueError("Task state/input binding mismatch")
            data["task_state"] = state
            if state.get("feature_semantics") is not None:
                from ai4ts.data_protocols.semantics import prepare_feature_semantics

                semantics = data.get("feature_semantics")
                if semantics is None:
                    raise ValueError("Missing input units declared by training state")
                prepare_feature_semantics(semantics["units"], binding["feature_columns"],
                                          binding["source_sha256"], state["feature_semantics"])
            if state["task"] == "forecasting":
                if state["target_features"] != binding.get("target_features") or state["n_pred_steps"] != binding.get(
                    "n_pred_steps"
                ):
                    raise ValueError("Forecast state/target binding mismatch")
                data["target_features"] = state["target_features"]
    return data


def _evaluate_imputation_forecasting(task, pred_data, gt_data, metrics_to_compute):
    """Evaluate imputation or forecasting predictions."""
    import numpy as np
    import torch

    from ..nn.functional import calc_mse, calc_mae, calc_rmse, calc_mre
    from ..utils.logging import logger

    if task == "forecasting":
        return _evaluate_forecasting(pred_data, gt_data, metrics_to_compute)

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
            from ai4ts.data_protocols.preprocessing import transform_values, validate_scaler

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
        _describe_regression_units(scores, gt_data, "per_feature", mask, values, target)
        return scores

    raise ValueError(f"Not a regression task: {task}")


def _evaluate_forecasting(pred_data, gt_data, metrics_to_compute):
    """Score known future targets, independently of historical input masking."""
    import numpy as np

    if "X_pred" not in gt_data:
        raise ValueError("Forecast evaluation requires future X_pred; historical X_ori is not a target")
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
        from ai4ts.data_protocols.preprocessing import transform_targets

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
    _describe_regression_units(result, gt_data, "per_target", mask, values, target)
    return result


def _describe_regression_units(result, data, group, mask, values, target):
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
            result[group].append({
                "feature": column, "scored_positions": int(selected.sum()),
                "raw": {"mae": float(np.abs(error).mean()), "mse": mse, "rmse": float(np.sqrt(mse))}
                if selected.any() else None,
            })
    for item in result[group]:
        unit = semantics["units"][item["feature"]]
        item["unit"] = unit
        item["metric_units"] = {
            "raw": {"mae": unit, "rmse": unit, "mse": "unknown" if unit == "unknown" else f"({unit})^2"},
            **({"standardized": "dimensionless"} if "scaler_state" in data else {}),
        }
    distinct = set(semantics["units"][c] for c in columns)
    result["raw_aggregate_unit"] = next(iter(distinct)) if len(distinct) == 1 else "mixed; no common physical unit"
    aggregate = result["raw_aggregate_unit"]
    result["raw_metric_units"] = {"mae": aggregate, "rmse": aggregate,
                                  "mse": f"({aggregate})^2" if len(distinct) == 1 and aggregate != "unknown" else aggregate}
    result["feature_semantics"] = semantics
    if "scaler_state" in data:
        result["standardized_unit"] = "dimensionless"


def _evaluate_classification(pred_data, gt_data, metrics_to_compute):
    """Score trained class indices; retain legacy class-1 positive metrics."""
    import numpy as np

    from sklearn import metrics

    targets = np.asarray(gt_data["y"])
    if targets.ndim != 1 and not (targets.ndim == 2 and targets.shape[1] == 1):
        raise ValueError("Classification targets must be sample labels, not per-time labels")
    targets = targets.reshape(-1)
    if not targets.size or not np.isfinite(targets).all() or not np.equal(targets, np.floor(targets)).all():
        raise ValueError("Classification targets require nonempty encoded integer labels")
    targets = targets.astype(np.int64)
    probabilities = pred_data.get("classification_proba")
    legacy = np.asarray(pred_data.get("classification", []))
    if (
        probabilities is None
        and legacy.ndim == 1
        and legacy.dtype.kind == "f"
        and not np.equal(legacy, np.floor(legacy)).all()
    ):
        probabilities = legacy
    if probabilities is None and np.asarray(pred_data.get("classification", [])).ndim == 2:
        probabilities = pred_data["classification"]  # Legacy probability output.
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        binary_categories = None
        if probabilities.ndim == 1 or (probabilities.ndim == 2 and probabilities.shape[1] == 1):
            positive = probabilities.reshape(-1)
            binary_categories = (positive >= 0.5).astype(np.int64)
            probabilities = np.column_stack((1 - positive, positive))
        if (
            probabilities.ndim != 2
            or probabilities.shape[0] != len(targets)
            or probabilities.shape[1] < 2
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid classification probabilities")
        n_classes = probabilities.shape[1]
        predicted = probabilities.argmax(axis=1) if binary_categories is None else binary_categories
        if (
            "classification_proba" in pred_data
            and "classification" in pred_data
            and np.asarray(pred_data["classification"]).ndim == 1
        ):
            if not np.array_equal(predicted, pred_data["classification"]):
                raise ValueError("Hard classes disagree with probability columns")
    else:
        if {"roc_auc", "pr_auc"}.intersection(metrics_to_compute):
            raise ValueError("Probability metrics require classification_proba; hard classes are not probabilities")
        predicted = np.asarray(pred_data["classification"])
        if (
            predicted.shape != targets.shape
            or not np.isfinite(predicted).all()
            or not np.equal(predicted, np.floor(predicted)).all()
        ):
            raise ValueError("Invalid hard classification output")
        n_classes = max(int(targets.max()), int(predicted.max())) + 1
    classes = gt_data.get("task_state", {}).get("classes")
    if classes is not None:
        if probabilities is not None and n_classes != len(classes):
            raise ValueError("Probability columns differ from training classes")
        n_classes = len(classes)
    if (targets < 0).any() or (targets >= n_classes).any() or (predicted < 0).any() or (predicted >= n_classes).any():
        raise ValueError("Class index outside training mapping")
    labels = np.arange(n_classes)
    p, r, f, _ = metrics.precision_recall_fscore_support(
        targets == 1, predicted == 1, labels=[False, True], zero_division=0
    )
    all_metrics = {
        "accuracy": float(metrics.accuracy_score(targets, predicted)),
        "precision": float(p[1]),
        "recall": float(r[1]),
        "f1": float(f[1]),
        "macro_f1": float(metrics.f1_score(targets, predicted, labels=labels, average="macro", zero_division=0)),
        "support": np.bincount(targets, minlength=n_classes).tolist(),
        "confusion_matrix": metrics.confusion_matrix(targets, predicted, labels=labels).tolist(),
    }
    reasons = {}
    if {"roc_auc", "pr_auc"}.intersection(metrics_to_compute):
        binary_truth = targets == 1
        if np.unique(binary_truth).size < 2:
            all_metrics.update(roc_auc=None, pr_auc=None)
            reasons = {
                name: "Class 1 versus rest requires both truth groups"
                for name in ("roc_auc", "pr_auc")
                if name in metrics_to_compute
            }
        else:
            positive = probabilities[:, 1]
            precision, recall, _ = metrics.precision_recall_curve(binary_truth, positive)
            all_metrics.update(
                roc_auc=float(metrics.roc_auc_score(binary_truth, positive)),
                pr_auc=float(metrics.auc(recall, precision)),
            )
    result = {name: all_metrics[name] for name in metrics_to_compute}
    result.update(
        scored_samples=len(targets),
        class_indices=labels.tolist(),
        macro_f1_policy="all training classes; zero_division=0",
        positive_class_index=1,
    )
    if classes is not None:
        result["classes"] = classes
    if reasons:
        result["undefined_metrics"] = reasons
    return result


def _evaluate_clustering(pred_data, gt_data, metrics_to_compute):
    """Score sample partitions; internal metrics require explicitly supplied 2D geometry."""
    import numpy as np
    from sklearn import metrics
    from ..nn.functional import calc_external_cluster_validation_metrics

    labels = np.asarray(pred_data.get("clustering", []))
    if (
        labels.ndim != 1
        or not len(labels)
        or not np.isfinite(labels).all()
        or not np.equal(labels, np.floor(labels)).all()
        or (labels < 0).any()
    ):
        raise ValueError("Clustering requires nonempty sample-level integer predictions")
    labels = labels.astype(int)
    external = {"rand_index", "adjusted_rand_index", "nmi", "cluster_purity"}
    internal = {
        "silhouette": metrics.silhouette_score,
        "chs": metrics.calinski_harabasz_score,
        "dbs": metrics.davies_bouldin_score,
    }
    result = {
        "scored_samples": len(labels),
        "predicted_clusters": int(len(np.unique(labels))),
        "external_status": "not_requested",
    }
    reasons = {}
    requested_external = external.intersection(metrics_to_compute)
    if requested_external:
        if "y" not in gt_data:
            result["external_status"] = "not_evaluated"
            for name in requested_external:
                result[name] = None
                reasons[name] = "No sample-level reference labels"
        else:
            truth = np.asarray(gt_data["y"])
            if truth.ndim == 2 and truth.shape[1] == 1:
                truth = truth[:, 0]
            if truth.shape != labels.shape or (truth.dtype.kind in "fc" and not np.isfinite(truth).all()):
                raise ValueError("Cluster reference labels must match sample predictions")
            if truth.dtype.kind == "S":
                truth = np.char.decode(truth, "utf-8")
            if truth.dtype.kind in "UO" and any(not str(v).strip() for v in truth):
                raise ValueError("Cluster reference labels cannot be missing")
            values = calc_external_cluster_validation_metrics(labels, truth)
            result.update({k: float(values[k]) for k in requested_external})
            result["external_status"] = "evaluated"
    requested_internal = set(internal).intersection(metrics_to_compute)
    if requested_internal:
        geometry_key = "z" if "z" in pred_data else "X"
        geometry = np.asarray(pred_data.get(geometry_key, []), dtype=float)
        if (
            geometry.ndim != 2
            or geometry.shape[0] != len(labels)
            or geometry.shape[1] < 1
            or not np.isfinite(geometry).all()
        ):
            raise ValueError("Internal clustering metrics require explicit finite 2D z geometry")
        result["internal_geometry"] = geometry_key
        for name in requested_internal:
            reason = None
            if not 1 < len(np.unique(labels)) < len(labels):
                reason = "Requires 2..n_samples-1 predicted clusters"
            else:
                try:
                    value = float(internal[name](geometry, labels))
                    if np.isfinite(value):
                        result[name] = value
                    else:
                        reason = "Non-finite metric for degenerate geometry"
                except ValueError as error:
                    reason = str(error)
            if reason:
                result[name] = None
                reasons[name] = reason
    if reasons:
        result["undefined_metrics"] = reasons
    return result


def _evaluate_anomaly(pred_data, gt_data, metrics_to_compute):
    """Evaluate genuine point labels and continuous scores, never class probabilities."""
    import numpy as np
    from sklearn import metrics

    scores = np.asarray(pred_data.get("anomaly_score", []), dtype=float)
    binary = np.asarray(pred_data.get("anomaly_detection", []))
    if "X" in gt_data:
        x = np.asarray(gt_data["X"], dtype=float)
        valid = np.asarray(gt_data.get("valid_mask", np.ones_like(x, dtype=bool)), dtype=bool)
        if x.ndim != 3 or valid.shape != x.shape:
            raise ValueError("Anomaly input validity must match [sample,time,feature]")
        eligible = (np.isfinite(x) & valid).any(axis=-1)
    else:
        eligible = np.asarray(pred_data.get("anomaly_valid_mask", np.ones_like(binary, dtype=bool)), dtype=bool)
    shape = eligible.shape
    if eligible.ndim != 2:
        raise ValueError("Anomaly evaluation requires point-level [sample,time] positions")
    if binary.size != eligible.size or (binary.ndim != 1 and binary.shape != shape):
        raise ValueError("Anomaly decisions must match point positions")
    binary = binary.reshape(shape)
    if "anomaly_valid_mask" in pred_data and not np.array_equal(pred_data["anomaly_valid_mask"], eligible):
        raise ValueError("Anomaly predicted validity differs from observed input")
    if not np.isin(binary[eligible], [0, 1]).all():
        raise ValueError("Anomaly decisions must be binary at scorable points")
    if scores.size:
        if scores.shape != shape or not np.isfinite(scores[eligible]).all():
            raise ValueError("Continuous anomaly scores must match scorable points")
        if "threshold" in pred_data:
            threshold = float(pred_data["threshold"])
            if (
                not np.isfinite(threshold)
                or threshold < 0
                or not np.array_equal(binary[eligible], scores[eligible] > threshold)
            ):
                raise ValueError("Anomaly decisions differ from the fixed threshold")
    result = {"scorable_positions": int(eligible.sum()), "scored_positions": 0, "status": "not_evaluated"}
    if "anomaly_y" not in gt_data:
        result["reason"] = "No genuine point-level anomaly_y truth"
        return result
    truth = np.asarray(gt_data["anomaly_y"], dtype=float)
    if truth.shape == (*shape, 1):
        truth = truth[..., 0]
    if truth.shape != shape or not np.isin(truth[np.isfinite(truth)], [0, 1]).all():
        raise ValueError("Anomaly truth requires matching point-level 0/1 labels")
    mask = eligible & np.isfinite(truth)
    if not mask.any():
        result["reason"] = "No scorable points with known anomaly truth"
        return result
    y, p = truth[mask].astype(int), binary[mask].astype(int)
    tn, fp, fn, tp = (int(v) for v in metrics.confusion_matrix(y, p, labels=[0, 1]).ravel())
    result.update(
        status="evaluated", scored_positions=int(mask.sum()), confusion_counts={"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    )
    basic = {
        "accuracy": metrics.accuracy_score(y, p),
        "precision": metrics.precision_score(y, p, zero_division=0),
        "recall": metrics.recall_score(y, p, zero_division=0),
        "f1": metrics.f1_score(y, p, zero_division=0),
    }
    result.update({k: float(v) for k, v in basic.items() if k in metrics_to_compute})
    reasons = {}
    for name in {"roc_auc", "pr_auc"}.intersection(metrics_to_compute):
        if not scores.size or len(np.unique(y)) != 2:
            result[name] = None
            reasons[name] = "Requires continuous scores and both true point classes"
        elif name == "roc_auc":
            result[name] = float(metrics.roc_auc_score(y, scores[mask]))
        else:
            precision, recall, _ = metrics.precision_recall_curve(y, scores[mask])
            result[name] = float(metrics.auc(recall, precision))
            result["pr_auc_definition"] = "Trapezoidal precision-recall area from continuous anomaly scores"
    if reasons:
        result["undefined_metrics"] = reasons
    return result


def _print_results(task, results):
    """Print evaluation results in a formatted table."""
    from ..utils.logging import logger

    logger.info(f"Evaluation results for task '{task}':")
    header = f"{'Metric':<30} {'Value':>15}"
    separator = "-" * 46
    print(separator)
    print(header)
    print(separator)
    for metric_name, value in results.items():
        if isinstance(value, (int, float)):
            print(f"{metric_name:<30} {value:>15.6f}")
        else:
            print(f"{metric_name}: {json.dumps(value, allow_nan=False)}")
    print(separator)


def _save_results(output_path, results):
    """Save evaluation results as JSON."""
    from ..utils.logging import logger

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
    logger.info(f"Evaluation results saved to {output_path}")


@click.command(name="evaluate", help="Evaluate model predictions against ground truth")
@click.option(
    "--predictions",
    required=True,
    type=click.Path(exists=True),
    help="Path to prediction results H5 file (as saved by predict command)",
)
@click.option("--ground_truth", required=True, type=click.Path(exists=True), help="Path to ground truth data H5 file")
@click.option(
    "--task",
    required=True,
    type=click.Choice(TASK_CHOICES),
    help="Task type for evaluation: imputation, classification, forecasting, anomaly_detection, clustering",
)
@click.option(
    "--metrics",
    default=None,
    type=str,
    help="Comma-separated metric names to compute (default: all applicable metrics for the task)",
)
@click.option(
    "--output",
    default=None,
    type=str,
    help="Path to save evaluation results as JSON (optional; if not given, only prints)",
)
def evaluate(predictions, ground_truth, task, metrics, output):
    """Execute the evaluate command."""
    from ..utils.logging import logger

    # Validate metrics if provided
    if metrics is not None:
        requested = [m.strip() for m in metrics.split(",")]
        valid = TASK_METRICS[task]
        for m in requested:
            assert m in valid, f"Metric '{m}' is not available for task '{task}'. Available metrics: {valid}"

    from ..data.saving.h5 import load_dict_from_h5
    from .data import _validate_bound_predictions

    _validate_bound_predictions(predictions, ground_truth)

    logger.info(f"Loading predictions from {predictions}...")
    pred_data = load_dict_from_h5(predictions)
    logger.info(f"Loading ground truth from {ground_truth}...")
    gt_data = load_imputation_ground_truth(ground_truth)

    # determine which metrics to compute
    if metrics is not None:
        metrics_to_compute = [m.strip() for m in metrics.split(",")]
    else:
        metrics_to_compute = TASK_METRICS[task]

    logger.info(f"Computing metrics for task '{task}': {metrics_to_compute}")

    if task in ("imputation", "forecasting"):
        results = _evaluate_imputation_forecasting(task, pred_data, gt_data, metrics_to_compute)
    elif task == "classification":
        results = _evaluate_classification(pred_data, gt_data, metrics_to_compute)
    elif task == "anomaly_detection":
        results = _evaluate_anomaly(pred_data, gt_data, metrics_to_compute)
    elif task == "clustering":
        results = _evaluate_clustering(pred_data, gt_data, metrics_to_compute)
    else:
        raise ValueError(f"Unknown task type: {task}")

    _print_results(task, results)

    if output is not None:
        _save_results(output, results)
