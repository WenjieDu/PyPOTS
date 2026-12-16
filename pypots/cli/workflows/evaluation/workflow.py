"""Load and score model predictions using task metrics."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from .anomaly import evaluate_anomaly
from .classification import evaluate_classification
from .clustering import evaluate_clustering
from .ground_truth import load_imputation_ground_truth
from .regression import evaluate_imputation_forecasting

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


def load_evaluation_data(predictions, ground_truth, logger):
    """Load the two H5 inputs after checking prediction binding."""
    from ....data.saving.h5 import load_dict_from_h5, validate_bound_predictions
    from ...data_payloads import read, verify_source
    from ...training_records import check_h5

    source = read(ground_truth)
    read(predictions, "predictions")
    check_h5(ground_truth)
    digest = check_h5(predictions)
    validate_bound_predictions(predictions, ground_truth)
    verify_source(ground_truth, source, digest)

    logger.info(f"Loading predictions from {predictions}...")
    pred_data = load_dict_from_h5(predictions)
    logger.info(f"Loading ground truth from {ground_truth}...")
    gt_data = load_imputation_ground_truth(ground_truth)
    return pred_data, gt_data


def score_predictions(task, pred_data, gt_data, metrics_to_compute):
    """Run the task evaluator on already loaded inputs."""
    if task in ("imputation", "forecasting"):
        return evaluate_imputation_forecasting(task, pred_data, gt_data, metrics_to_compute)
    elif task == "classification":
        return evaluate_classification(pred_data, gt_data, metrics_to_compute)
    elif task == "anomaly_detection":
        return evaluate_anomaly(pred_data, gt_data, metrics_to_compute)
    elif task == "clustering":
        return evaluate_clustering(pred_data, gt_data, metrics_to_compute)
    else:
        raise ValueError(f"Unknown task type: {task}")
