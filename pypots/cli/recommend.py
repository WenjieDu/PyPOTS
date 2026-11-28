"""
CLI command to recommend model hyperparameters based on data properties.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os

import click

from .base import safe_print


def _get_data_properties(data_path):
    """Extract dimensions and missingness from prepared training windows."""
    import h5py
    import numpy as np

    if os.path.splitext(data_path)[1].lower() not in (".h5", ".hdf5"):
        raise click.BadParameter("provide a prepared training H5 file (.h5 or .hdf5)", param_hint="--data")
    try:
        with h5py.File(data_path, "r") as handle:
            split_role = handle.attrs.get("split_role", "train")
            if isinstance(split_role, bytes):
                split_role = split_role.decode()
            if split_role != "train":
                raise click.BadParameter(f"training H5 required, got the {split_role} split", param_hint="--data")
            dataset = handle.get("X")
            if (
                not isinstance(dataset, h5py.Dataset)
                or dataset.ndim != 3
                or not dataset.size
                or dataset.dtype.kind not in "biuf"
            ):
                raise click.BadParameter(
                    "training H5 must contain a nonempty numeric X array shaped (samples, steps, features)",
                    param_hint="--data",
                )
            X = dataset[()]
            labels = handle.get("y")
            if isinstance(labels, h5py.Dataset) and labels.dtype.kind in "biuf":
                y = np.asarray(labels[()])
                n_classes = int(np.unique(y[np.isfinite(y)]).size) or None
            else:
                n_classes = None
    except OSError as error:
        raise click.BadParameter("could not open the training H5 file", param_hint="--data") from error
    n_samples, n_steps, n_features = X.shape
    return {
        "n_samples": n_samples,
        "n_steps": n_steps,
        "n_features": n_features,
        "missing_rate": float(np.isnan(X).sum() / X.size),
        "n_classes": n_classes,
    }


def _recommend_hyperparams(task, model_name, n_steps, n_features, n_samples, missing_rate=0.0, n_classes=None):
    """Generate recommended hyperparameters based on data properties.

    Returns a config dict ready for YAML serialization.
    """
    # determine data scale
    if n_features <= 10:
        scale = "small"
    elif n_features <= 50:
        scale = "medium"
    else:
        scale = "large"

    # base recommendations by scale
    scale_defaults = {
        "small": {"d_model": 64, "n_layers": 2, "d_ffn": 128, "dropout": 0.1},
        "medium": {"d_model": 128, "n_layers": 2, "d_ffn": 256, "dropout": 0.1},
        "large": {"d_model": 256, "n_layers": 3, "d_ffn": 512, "dropout": 0.2},
    }
    defaults = scale_defaults[scale]

    d_model = defaults["d_model"]
    n_layers = defaults["n_layers"]
    d_ffn = defaults["d_ffn"]
    dropout = defaults["dropout"]

    # compute n_heads: largest divisor of d_model that is <= 8
    n_heads = 1
    for h in [8, 4, 2, 1]:
        if d_model % h == 0:
            n_heads = h
            break

    d_k = d_model // n_heads
    d_v = d_model // n_heads

    # training parameters
    batch_size = min(32, max(8, n_samples // 8))
    # round to nearest power of 2
    batch_size = 2 ** max(3, min(5, int(batch_size).bit_length() - 1))

    if n_samples < 500:
        epochs = 200
        patience = 20
    elif n_samples < 5000:
        epochs = 100
        patience = 15
    else:
        epochs = 50
        patience = 10

    # adjust for high missing rate
    if missing_rate > 0.5:
        epochs = int(epochs * 1.5)
        patience = int(patience * 1.5)

    from .utils import generate_model_config_template

    try:
        config = generate_model_config_template(task, model_name)
    except ValueError as error:
        raise click.BadParameter(str(error), param_hint="--model") from error

    # Fill the shared template with recommendations for this constructor.
    model_config = {}

    model_name_upper = model_name.upper()

    if model_name_upper == "SAITS":
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "d_model": d_model,
                "n_heads": n_heads,
                "d_k": d_k,
                "d_v": d_v,
                "d_ffn": d_ffn,
                "dropout": dropout,
            }
        )

    elif model_name_upper == "TIMESNET":
        top_k = min(3, n_steps // 4) if n_steps > 8 else 1
        n_kernels = 6
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "top_k": top_k,
                "d_model": d_model,
                "d_ffn": d_ffn,
                "n_kernels": n_kernels,
                "dropout": dropout,
            }
        )
        if task == "classification" and n_classes is not None:
            model_config["n_classes"] = n_classes

    elif model_name_upper == "TEFN":
        n_pred_steps = max(1, n_steps // 4)
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_pred_steps": n_pred_steps,
                "n_pred_features": n_features,
                "n_fod": 2,
                "apply_nonstationary_norm": False,
            }
        )

    elif model_name_upper == "CRLI":
        n_clusters = n_classes if n_classes else 3
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_clusters": n_clusters,
                "n_generator_layers": n_layers,
                "rnn_hidden_size": d_model,
                "rnn_cell_type": "GRU",
                "lambda_kmeans": 1.0,
            }
        )

    elif model_name_upper == "TIMEMIXER":
        downsampling_layers = min(3, max(1, int(n_steps).bit_length() - 3))
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "d_model": d_model,
                "d_ffn": d_ffn,
                "top_k": min(3, n_steps // 4) if n_steps > 8 else 1,
                "dropout": dropout,
                "downsampling_layers": downsampling_layers,
                "downsampling_window": 2,
            }
        )
        if task == "anomaly_detection":
            model_config["anomaly_rate"] = 0.05

    else:
        # generic fallback — include common params
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "d_model": d_model,
                "d_ffn": d_ffn,
                "dropout": dropout,
            }
        )
        if n_classes is not None:
            model_config["n_classes"] = n_classes

    training_config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "saving_path": f"./results/{model_name.lower()}",
        "model_saving_strategy": "best",
    }
    config["model"].update({key: value for key, value in model_config.items() if key in config["model"]})
    config["training"].update({key: value for key, value in training_config.items() if key in config["training"]})
    return config


# default model for each task
_DEFAULT_MODELS = {
    "imputation": "SAITS",
    "classification": "TimesNet",
    "forecasting": "TEFN",
    "clustering": "CRLI",
    "anomaly_detection": "TimeMixer",
}


@click.command(name="recommend", help="Recommend model hyperparameters based on data properties")
@click.option(
    "--task",
    required=True,
    type=click.Choice(["imputation", "classification", "forecasting", "clustering", "anomaly_detection"]),
    help="Target task type",
)
@click.option(
    "--model", "model_name", default=None, type=str, help="Model name (default: recommended model for the task)"
)
@click.option(
    "--data",
    "data_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Prepared training data (.h5 or .hdf5)",
)
@click.option("--n_steps", type=click.IntRange(min=1), help="Training window length (without --data)")
@click.option("--n_features", type=click.IntRange(min=1), help="Number of model input features (without --data)")
@click.option("--n_samples", type=click.IntRange(min=1), help="Number of training samples (without --data)")
@click.option("--n_classes", type=click.IntRange(min=1), help="Number of classes for classification/clustering")
@click.option("--output", "output_path", default=None, type=str, help="Save recommended config to YAML file")
def recommend(task, model_name, data_path, n_steps, n_features, n_samples, n_classes, output_path):
    """Recommend model hyperparameters based on data properties.

    Supply a prepared training H5 (--data) or model input dimensions (--n_steps, --n_features).
    Review any remaining placeholders in the generated config before training.
    """
    from ..utils.logging import logger

    # resolve model name
    if model_name is None:
        model_name = _DEFAULT_MODELS.get(task, "SAITS")
        logger.info(f"No model specified. Using default for '{task}': {model_name}")

    # get data properties
    if data_path is not None:
        if any(value is not None for value in (n_steps, n_features, n_samples)):
            raise click.UsageError("Use either --data or explicit --n_steps, --n_features and optional --n_samples.")
        logger.info(f"Extracting data properties from {data_path}")
        props = _get_data_properties(data_path)
        n_steps = props["n_steps"]
        n_features = props["n_features"]
        n_samples = props["n_samples"]
        missing_rate = props["missing_rate"]
        if props["n_classes"] is not None and n_classes is None:
            n_classes = props["n_classes"]
    else:
        if n_steps is None or n_features is None:
            raise click.UsageError("Provide a training H5 with --data or both --n_steps and --n_features.")
        if n_samples is None:
            n_samples = 1000  # assume medium size
        missing_rate = 0.1  # assume moderate missing rate

    logger.info(
        f"Data properties: n_samples={n_samples}, n_steps={n_steps}, "
        f"n_features={n_features}, missing_rate={missing_rate:.2%}"
    )

    # generate recommendations
    config = _recommend_hyperparams(
        task=task,
        model_name=model_name,
        n_steps=n_steps,
        n_features=n_features,
        n_samples=n_samples,
        missing_rate=missing_rate,
        n_classes=n_classes,
    )

    # Bind the exact training file supplied by the caller.
    if data_path is not None:
        training_path = os.path.abspath(data_path)
        ext = os.path.splitext(data_path)[1]
        validation_path = os.path.join(os.path.dirname(training_path), f"val{ext}")
        config["data"]["train_set"] = training_path
        config["data"]["val_set"] = (
            validation_path if validation_path != training_path and os.path.isfile(validation_path) else None
        )

    # save to YAML if requested
    if output_path:
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required to save config files. Install: pip install pyyaml")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        logger.info(f"Saved recommended config to {output_path}")

    # print recommendation
    safe_print(f"\n{'=' * 65}")
    safe_print(f"Recommended Configuration: {model_name} for {task}")
    safe_print(f"{'=' * 65}")

    safe_print("\n  Data properties:")
    safe_print(f"    n_samples:    {n_samples}")
    safe_print(f"    n_steps:      {n_steps}")
    safe_print(f"    n_features:   {n_features}")
    safe_print(f"    missing_rate: {missing_rate:.2%}")
    if n_classes:
        safe_print(f"    n_classes:    {n_classes}")

    safe_print("\n  Model hyperparameters:")
    for k, v in config["model"].items():
        if k != "name":
            safe_print(f"    {k}: {v}")

    safe_print("\n  Training parameters:")
    for k, v in config["training"].items():
        safe_print(f"    {k}: {v}")

    if output_path:
        safe_print(f"\n  Config saved to: {output_path}")
        safe_print(f"\n  After reviewing the config: pypots-cli train --config {output_path}")
    else:
        safe_print(
            f"\n  To save: pypots-cli recommend --task {task} --model {model_name} "
            f"(--data TRAIN.h5 or --n_steps STEPS --n_features FEATURES) --output config.yaml"
        )

    safe_print(f"{'=' * 65}\n")
