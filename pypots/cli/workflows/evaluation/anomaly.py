"""Score point-level anomaly decisions and continuous scores."""

from pypots.utils.refusals import refusal

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


def evaluate_anomaly(pred_data, gt_data, metrics_to_compute):
    """Evaluate genuine point labels and continuous scores, never class probabilities."""
    import numpy as np
    from sklearn import metrics

    scores = np.asarray(pred_data.get("anomaly_score", []), dtype=float)
    binary = np.asarray(pred_data.get("anomaly_detection", []))
    # `y` holds point labels only as [sample,time]: one label per sample is a class
    key = "anomaly_y" if "anomaly_y" in gt_data else "y" if np.ndim(gt_data.get("y")) > 1 else None
    truth = None if key is None else np.asarray(gt_data[key], dtype=float)
    if truth is not None and truth.ndim == 3 and truth.shape[-1] == 1:
        truth = truth[..., 0]
    if "X" in gt_data:
        x = np.asarray(gt_data["X"], dtype=float)
        valid = np.asarray(gt_data.get("valid_mask", np.ones_like(x, dtype=bool)), dtype=bool)
        if x.ndim != 3 or valid.shape != x.shape:
            raise refusal(
                ValueError("Anomaly input validity must match [sample,time,feature]"),
                "DATASET_INVALID",
                variant="matching_dataset",
                details={"check": "validity_shape", "field": "anomaly"},
            )
        eligible = (np.isfinite(x) & valid).any(axis=-1)
    else:
        positions = binary if truth is None else truth
        eligible = np.asarray(pred_data.get("anomaly_valid_mask", np.ones_like(positions, dtype=bool)), dtype=bool)
    shape = eligible.shape
    if eligible.ndim != 2:
        raise refusal(
            ValueError("Anomaly evaluation requires point-level [sample,time] positions"),
            "DATASET_INVALID",
            variant="matching_dataset",
            details={"check": "point_positions", "field": "anomaly"},
        )
    if binary.size != eligible.size or (binary.ndim != 1 and binary.shape != shape):
        raise refusal(
            ValueError("Anomaly decisions must match point positions"),
            "DATASET_INVALID",
            variant="matching_dataset",
            details={"check": "decision_shape", "field": "anomaly"},
        )
    binary = binary.reshape(shape)
    if "anomaly_valid_mask" in pred_data and not np.array_equal(pred_data["anomaly_valid_mask"], eligible):
        raise refusal(
            ValueError("Anomaly predicted validity differs from observed input"),
            "DATASET_INVALID",
            variant="matching_dataset",
            details={"check": "validity_binding", "field": "anomaly"},
        )
    if not np.isin(binary[eligible], [0, 1]).all():
        raise refusal(
            ValueError("Anomaly decisions must be binary at scorable points"),
            "DATASET_INVALID",
            variant="matching_dataset",
            details={"check": "binary_decisions", "field": "anomaly"},
        )
    if scores.size:
        if scores.shape != shape or not np.isfinite(scores[eligible]).all():
            raise refusal(
                ValueError("Continuous anomaly scores must match scorable points"),
                "DATASET_INVALID",
                variant="matching_dataset",
                details={"check": "score_shape", "field": "anomaly"},
            )
        if "threshold" in pred_data:
            threshold = float(pred_data["threshold"])
            if (
                not np.isfinite(threshold)
                or threshold < 0
                or not np.array_equal(binary[eligible], scores[eligible] > threshold)
            ):
                raise refusal(
                    ValueError("Anomaly decisions differ from the fixed threshold"),
                    "DATASET_INVALID",
                    variant="matching_dataset",
                    details={"check": "threshold_binding", "field": "anomaly"},
                )
    result = {"scorable_positions": int(eligible.sum()), "scored_positions": 0, "status": "not_evaluated"}
    if truth is None:
        result["reason"] = "No genuine point-level anomaly_y truth"
        return result
    if truth.shape != shape or not np.isin(truth[np.isfinite(truth)], [0, 1]).all():
        raise refusal(
            ValueError("Anomaly truth requires matching point-level 0/1 labels"),
            "EVALUATION_TRUTH_MISSING",
            variant="recover",
            details={"field": "labels", "task": "anomaly_detection"},
        )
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
