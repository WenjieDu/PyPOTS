"""Data-shape heuristics for model and training configuration."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math

from .cli.utils import generate_model_config_template


def recommend_hyperparams(
    task,
    model_name,
    n_steps,
    n_features,
    n_samples,
    missing_rate=0.0,
    n_classes=None,
    n_pred_steps=None,
    n_pred_features=None,
):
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

    config = generate_model_config_template(task, model_name)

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
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_pred_steps": n_pred_steps or max(1, n_steps // 4),
                "n_pred_features": n_pred_features or n_features,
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

    if task == "forecasting" and n_pred_steps is not None:
        model_config.update(n_pred_steps=n_pred_steps, n_pred_features=n_pred_features)
        if model_name_upper == "DLINEAR":
            model_config["moving_avg_window_size"] = 3
        elif model_name_upper == "MIXLINEAR":
            model_config["lpf"] = min(2, math.ceil(n_steps / config["model"]["period_len"]))
        elif model_name_upper == "TIMEMIXER":
            model_config["term"] = "short" if n_pred_steps <= 24 else "long"
        elif model_name_upper == "FITS":
            model_config["cut_freq"] = min(16, n_steps // 2 + 1)
        elif model_name_upper == "SEGRNN":
            model_config["seg_len"] = 2 if n_steps % 2 == n_pred_steps % 2 == 0 else 1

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
