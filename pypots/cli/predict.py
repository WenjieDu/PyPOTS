"""CLI command to predict with a trained model."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from .agent_contract import publish
from .compose import SPEC_PATH
from .data_payloads import read
from .training_payloads import predictions
from .workflows.model_registry import SUPPORTED_TASKS
from .workflows.prediction import predict_model


@click.command(name="predict", help="Run predictions with a trained PyPOTS model")
@click.option("--model_path", required=True, type=click.Path(exists=True), help="Path to the saved .pypots model file")
@click.option("--test_set", required=True, type=click.Path(exists=True), help="Path to the test data (H5 file)")
@click.option(
    "--config",
    default=None,
    type=click.Path(exists=True),
    help="Path to the config file used for training (recommended, needed for correct model architecture)",
)
@click.option(
    "--task",
    type=click.Choice(SUPPORTED_TASKS),
    default=None,
    help="Task type override (read from config if not given)",
)
@click.option("--model", default=None, type=str, help="Model class name override (read from config if not given)")
@click.option(
    "--model-spec",
    type=SPEC_PATH,
    help="Validate against the forecasting, imputation, or classification spec in the composed checkpoint",
)
@click.option(
    "--model-class",
    "model_class_ref",
    default=None,
    type=str,
    help="Load a user-written model class, FILE.py:Class or package.module:Class (imports and runs that code)",
)
@click.option(
    "--output",
    default=None,
    type=str,
    help="Path to save prediction results as an H5 file. If not given, only print a summary.",
)
@click.option("--device", default=None, type=str, help="Device override (e.g. 'cpu', 'cuda:0')")
@click.option("--file_type", default="hdf5", type=str, help="Input file type for the test set (default: hdf5)")
@click.option("--threshold", type=float, help="Anomaly detection only. Apply a finite nonnegative cutoff to scores.")
@click.option("--return-scores", is_flag=True, help="Anomaly detection only. Return scores without requiring a cutoff.")
@click.option("--trusted-legacy", is_flag=True, help="Allow code-executing legacy deserialization; trusted files only.")
def predict(
    model_path,
    test_set,
    config,
    task,
    model,
    model_spec,
    model_class_ref,
    output,
    device,
    file_type,
    trusted_legacy,
    threshold,
    return_scores,
):
    """Execute the predict command."""

    import numpy as np

    from ..utils.logging import logger

    read(model_path, "model")
    source = read(test_set)
    results = predict_model(
        model_path,
        test_set,
        config,
        task,
        model,
        model_spec,
        model_class_ref,
        device,
        file_type,
        trusted_legacy=trusted_legacy,
        threshold=threshold,
        return_scores=return_scores,
    )

    # Print a summary of results
    logger.info("Prediction finished. Results summary:")
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            logger.info(f"  {key}: ndarray, shape={value.shape}, dtype={value.dtype}")
        elif hasattr(value, "shape"):
            logger.info(f"  {key}: {type(value).__name__}, shape={value.shape}")
        else:
            logger.info(f"  {key}: {type(value).__name__}, value={value}")

    # Optionally save results to H5
    if output is not None:
        predictions(results, output, test_set, input_row=source)
        logger.info(f"Predictions saved to '{output}'")

    publish(
        {
            "predictions": [
                {"key": key, "shape": list(value.shape)} for key, value in results.items() if hasattr(value, "shape")
            ],
        }
    )
    logger.info("Predict command completed successfully.")
