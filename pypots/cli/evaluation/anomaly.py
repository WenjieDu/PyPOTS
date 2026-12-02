"""Score point-level anomaly decisions and continuous scores."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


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
