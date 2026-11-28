"""
CLI command for benchmarking multiple models on the same dataset.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
import json
from pathlib import Path

import click

from .base import safe_print
from .utils import get_model_class, load_config, merge_config_with_overrides, resolve_criterion_params


def _compute_metrics(task: str, prediction_results: dict, test_set: str, metrics_list: list) -> dict:
    """Compute requested metrics for a single model's predictions.

    Parameters
    ----------
    task : str
        The task type.
    prediction_results : dict
        The dict returned by model.predict().
    test_set : str
        Path to the test set H5 file (used to load ground truth).
    metrics_list : list
        List of metric names to compute.

    Returns
    -------
    metrics : dict
        Mapping from metric name to its computed value.
    """

    metrics = {}
    if task in ("imputation", "forecasting"):
        from .evaluate import _evaluate_imputation_forecasting, load_imputation_ground_truth

        return _evaluate_imputation_forecasting(
            task, prediction_results, load_imputation_ground_truth(test_set), [name.lower() for name in metrics_list]
        )

    if task == "classification":
        from .evaluate import _evaluate_classification, load_imputation_ground_truth

        return _evaluate_classification(
            prediction_results, load_imputation_ground_truth(test_set), [name.lower() for name in metrics_list]
        )

    if task in ("clustering", "anomaly_detection"):
        from .evaluate import _evaluate_anomaly, _evaluate_clustering, load_imputation_ground_truth

        evaluator = _evaluate_clustering if task == "clustering" else _evaluate_anomaly
        return evaluator(prediction_results, load_imputation_ground_truth(test_set), [m.lower() for m in metrics_list])
    from ..utils.logging import logger as _logger

    _logger.warning(f"Metric computation not implemented for task '{task}'. Returning empty metrics.")

    return metrics


def _print_comparison_table(task: str, all_results: dict, metrics_list: list):
    """Print a formatted comparison table of benchmark results.

    Parameters
    ----------
    task : str
        The task type.
    all_results : dict
        Mapping from model name to its metrics dict.
    metrics_list : list
        Ordered list of metric names for column headers.
    """
    # Determine which metrics actually have values
    available_metrics = []
    for m in metrics_list:
        m_lower = m.lower()
        if any(m_lower in model_metrics for model_metrics in all_results.values()):
            available_metrics.append(m_lower)

    if not available_metrics:
        # Fall back: collect all metric keys across models
        for model_metrics in all_results.values():
            for k in model_metrics:
                if k not in available_metrics:
                    available_metrics.append(k)

    # Column widths
    model_col_width = max(15, max((len(name) for name in all_results), default=5) + 2)
    metric_col_width = 10

    header_line = f"{'Model':<{model_col_width}}"
    for m in available_metrics:
        header_line += f"| {m.upper():<{metric_col_width}}"

    separator_width = model_col_width + (metric_col_width + 2) * len(available_metrics)

    safe_print("\n" + "=" * separator_width)
    safe_print(f"Benchmark Results - Task: {task}")
    safe_print("=" * separator_width)
    safe_print(header_line)
    safe_print("-" * separator_width)

    for model_name, model_metrics in all_results.items():
        row = f"{model_name:<{model_col_width}}"
        for m in available_metrics:
            value = model_metrics.get(m)
            if isinstance(value, (int, float)):
                row += f"| {value:<{metric_col_width}.4f}"
            elif value is not None:
                row += f"| {json.dumps(value, allow_nan=False):<{metric_col_width}}"
            else:
                row += f"| {'N/A':<{metric_col_width}}"
        safe_print(row)

    safe_print("=" * separator_width + "\n")


def _save_results(output_path: str, task: str, all_results: dict):
    """Save benchmark results to a JSON file.

    Parameters
    ----------
    output_path : str
        File path for the output JSON.
    task : str
        The task type.
    all_results : dict
        Mapping from model name to its metrics dict.
    """
    output = {
        "task": task,
        "results": all_results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    from ..utils.logging import logger

    logger.info(f"Benchmark results saved to {output_path}")


def _resolve_output_path(config_path: str, configured_output: str | None, cli_output: str | None) -> str | None:
    """Resolve benchmark output while containing paths sourced from config files.

    A path passed explicitly with ``--output`` is an intentional user choice and
    may point anywhere the process can write. A path read indirectly from a
    benchmark config is constrained to the config directory (or a child of it)
    so an untrusted/shared config cannot redirect writes elsewhere.
    """
    if cli_output is not None:
        return str(Path(cli_output).expanduser().resolve())
    if configured_output is None:
        return None

    config_dir = Path(config_path).expanduser().resolve().parent
    candidate = Path(configured_output).expanduser()
    if not candidate.is_absolute():
        candidate = config_dir / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(config_dir)
    except ValueError as exc:
        raise click.BadParameter(
            "output paths from a benchmark config must stay within the config directory; "
            "use --output to explicitly write elsewhere",
            param_hint="output",
        ) from exc
    return str(candidate)


def _checkup(config_path: str):
    """Validate the benchmark configuration before running."""
    cfg = load_config(config_path)

    task = cfg.get("task")
    assert task is not None, "Benchmark config must specify a 'task' field."

    models = cfg.get("models")
    assert models and len(models) > 0, "Benchmark config must specify at least one model in 'models'."

    data = cfg.get("data")
    assert data is not None, "Benchmark config must specify a 'data' section."
    assert "train_set" in data, "Benchmark config 'data' must include 'train_set'."
    assert "test_set" in data, "Benchmark config 'data' must include 'test_set'."

    # Validate that all model classes can be resolved
    for model_entry in models:
        name = model_entry.get("name")
        assert name is not None, "Each model entry must have a 'name' field."
        get_model_class(task, name)


@click.command(name="benchmark", help="Benchmark multiple models on the same dataset and compare metrics")
@click.option(
    "--config", required=True, type=click.Path(exists=True), help="Path to YAML/JSON benchmark configuration file"
)
@click.option("--device", default=None, type=str, help="Override device for all models (e.g. cpu, cuda:0)")
@click.option("--seed", type=int, default=None, help="Override random seed for reproducibility")
@click.option("--output", default=None, type=str, help="Override output file path for benchmark results JSON")
@click.option(
    "--artifacts_dir", type=click.Path(), help="New directory for per-candidate predictions, config and checkpoint"
)
def benchmark(config, device, seed, output, artifacts_dir=None):
    """Execute the benchmark: train each model, predict, compute metrics, and report results."""

    from ..utils.logging import logger
    from ..utils.random import set_random_seed

    # Load config and merge CLI overrides
    cfg = load_config(config)
    output_path = _resolve_output_path(config, cfg.get("output"), output)
    cfg = merge_config_with_overrides(cfg, {"device": device, "seed": seed})

    task = cfg["task"]
    models_cfg = cfg["models"]
    data_cfg = cfg["data"]
    metrics_list = cfg.get("metrics", ["mse", "mae"])
    resolved_device = cfg.get("device")
    resolved_seed = cfg.get("seed", 2024)

    # Set random seed
    set_random_seed(resolved_seed)
    logger.info(f"Random seed set to {resolved_seed}")

    # Validate all models exist before starting any training
    _checkup(config)
    logger.info(f"Benchmark starting — task: {task}, models: {[m['name'] for m in models_cfg]}")

    # Load data paths
    train_set = data_cfg["train_set"]
    val_set = data_cfg.get("val_set")
    test_set = data_cfg["test_set"]

    # Collect results for each model
    all_results = {}
    failures = {}
    artifact_root = Path(artifacts_dir or cfg["artifacts_dir"]) if artifacts_dir or cfg.get("artifacts_dir") else None
    if artifact_root:
        if len({entry["name"] for entry in models_cfg}) != len(models_cfg):
            raise ValueError("Candidate names must be unique")
        artifact_root.mkdir(parents=True, exist_ok=False)

    for model_entry in models_cfg:
        model_name = model_entry["name"]
        model_params = model_entry.get("params", {})

        # Resolve model class
        model_class = get_model_class(task, model_name)

        # Build kwargs: merge model params with device override
        kwargs = dict(model_params)
        if resolved_device is not None:
            kwargs["device"] = resolved_device

        # Filter kwargs to only those accepted by the model's __init__
        sig = inspect.signature(model_class.__init__)
        accepted_params = set(sig.parameters.keys()) - {"self"}
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_var_keyword:
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in accepted_params}
            skipped = set(kwargs.keys()) - set(filtered_kwargs.keys())
            if skipped:
                logger.warning(f"Skipping parameters not accepted by {model_name}: {skipped}")
            kwargs = filtered_kwargs

        try:
            model = model_class(**resolve_criterion_params(kwargs))
            from ..base import BaseNNModel

            if task != "imputation" or isinstance(model, BaseNNModel):
                logger.info(f"Training model {model_name}...")
                model.fit(train_set=train_set, val_set=val_set)
            logger.info(f"Predicting with model {model_name}...")
            results = model.predict(test_set)
            model_metrics = _compute_metrics(task, results, test_set, metrics_list)
            if artifact_root:
                from ..data.saving.h5 import save_bound_predictions

                candidate = artifact_root / model_name
                candidate.mkdir()
                # Resolve simple constructor defaults, retaining version-bound class defaults for objects.
                effective = {
                    key: value.default
                    for key, value in sig.parameters.items()
                    if key != "self"
                    and value.default is not inspect.Parameter.empty
                    and isinstance(value.default, (str, int, float, bool, type(None)))
                }
                effective.update(kwargs)
                with open(candidate / "config.json", "w", encoding="utf-8") as stream:
                    json.dump(
                        {"name": model_name, "task": task, "params": effective, "seed": resolved_seed}, stream, indent=2
                    )
                save_bound_predictions(results, candidate / "predictions.h5", test_set)
                with open(candidate / "metrics.json", "w", encoding="utf-8") as stream:
                    json.dump(model_metrics, stream, indent=2, allow_nan=False)
                if isinstance(model, BaseNNModel):
                    model.save(str(candidate / "model.pypots"))
                    if not (candidate / "model.pypots").is_file():
                        raise RuntimeError("Model checkpoint was not saved")
            all_results[model_name] = model_metrics
            logger.info(f"Model {model_name} metrics: {model_metrics}")
        except Exception as error:
            if not artifact_root:
                raise
            failures[model_name] = {"type": type(error).__name__, "message": str(error)}
            logger.error(f"Candidate {model_name} failed: {error}")
        if artifact_root:
            with open(artifact_root / "failures.json", "w", encoding="utf-8") as stream:
                json.dump(failures, stream, indent=2)
            _save_results(str(artifact_root / "results.json"), task, all_results)

    # Print comparison table
    _print_comparison_table(task, all_results, metrics_list)

    # Save results to JSON if output path is specified
    if output_path:
        _save_results(output_path, task, all_results)
    return all_results
