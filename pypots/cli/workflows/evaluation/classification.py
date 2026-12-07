"""Score classification outputs and describe per-class results."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pypots.utils.refusals import refusal


def evaluate_classification(pred_data, gt_data, metrics_to_compute):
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
            and not np.array_equal(predicted, pred_data["classification"])
        ):
            raise ValueError("Hard classes disagree with probability columns")
    else:
        if {"roc_auc", "pr_auc"}.intersection(metrics_to_compute):
            raise refusal(
                ValueError(
                    "Probability metrics require classification_proba; hard classes are not probabilities. "
                    "Set --predictions to an H5 with classification_proba from the same held-out set."
                ),
                "EVALUATION_TRUTH_MISSING",
                variant="recover",
                message="Probability metrics require classification_proba; hard classes are not probabilities.",
                details={"field": "classification_proba", "task": "classification"},
            )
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
