"""CLI command to evaluate model predictions against ground truth."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os

import click

from ..utils import tsa_cli_core as core
from .agent_contract import publish
from .base import safe_print
from .data_payloads import invalid
from .training_payloads import save_json, scoring
from .training_records import bad
from .workflows.evaluation.anomaly import evaluate_anomaly
from .workflows.evaluation.classification import evaluate_classification
from .workflows.evaluation.clustering import evaluate_clustering
from .workflows.evaluation.ground_truth import load_imputation_ground_truth
from .workflows.evaluation.regression import (
    describe_regression_units,
    evaluate_forecasting,
    evaluate_imputation_forecasting,
    imputation_scoring_mask,
)
from .workflows.evaluation.workflow import TASK_CHOICES, TASK_METRICS, load_evaluation_data, score_predictions

# Retain the original helper imports for existing callers.
_evaluate_anomaly = evaluate_anomaly
_evaluate_classification = evaluate_classification
_evaluate_clustering = evaluate_clustering
_describe_regression_units = describe_regression_units
_evaluate_forecasting = evaluate_forecasting
_evaluate_imputation_forecasting = evaluate_imputation_forecasting

__all__ = [
    "_describe_regression_units",
    "_evaluate_anomaly",
    "_evaluate_classification",
    "_evaluate_clustering",
    "_evaluate_forecasting",
    "_evaluate_imputation_forecasting",
    "describe_regression_units",
    "evaluate",
    "evaluate_anomaly",
    "evaluate_classification",
    "evaluate_clustering",
    "evaluate_forecasting",
    "evaluate_imputation_forecasting",
    "imputation_scoring_mask",
    "load_imputation_ground_truth",
]


def _print_results(task, results):
    """Print evaluation results in a formatted table."""
    from ..utils.logging import logger

    logger.info(f"Evaluation results for task '{task}':")
    header = f"{'Metric':<30} {'Value':>15}"
    separator = "-" * 46
    safe_print(separator)
    safe_print(header)
    safe_print(separator)
    for metric_name, value in results.items():
        if isinstance(value, (int, float)):
            safe_print(f"{metric_name:<30} {value:>15.6f}")
        else:
            safe_print(f"{metric_name}: {json.dumps(value, allow_nan=False)}")
    safe_print(separator)


def _save_results(output_path, results):
    """Save evaluation results as JSON."""
    from ..utils.logging import logger

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    save_json(output_path, results, "metrics", indent=4)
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
            if m not in valid:
                bad("--metrics", f"Metric '{m}' is not available for task '{task}'. Available metrics: {valid}")

    pred_data, gt_data = load_evaluation_data(predictions, ground_truth, logger)

    # determine which metrics to compute
    if metrics is not None:
        metrics_to_compute = [m.strip() for m in metrics.split(",")]
    else:
        metrics_to_compute = TASK_METRICS[task]

    logger.info(f"Computing metrics for task '{task}': {metrics_to_compute}")

    try:
        results = score_predictions(task, pred_data, gt_data, metrics_to_compute)
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as error:
        message = f"{error}. Inspect --predictions {predictions!r} and --ground_truth {ground_truth!r} for task {task}."
        if core.carries_contract(error):
            raise click.ClickException(message) from error
        field = error.args[0] if isinstance(error, KeyError) else task
        invalid(field, "scoring", message)

    scores, extras = scoring(results)
    _print_results(task, results)

    if output is not None:
        _save_results(output, results)

    publish({"task": task, "metrics": scores, **extras})
