"""Train and score benchmark candidates and write their artifacts."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
from pathlib import Path

import click

from pypots.utils._model_registry import check_constructor
from pypots.utils.refusals import refusal

from ..base import training_log
from ..training_payloads import benchmark, candidate_failed, checkpoints, predictions, save_json
from ..training_records import bad, benchmark_fields, check_h5
from ..training_records import config as load_config
from .configuration import merge_config_with_overrides
from .evaluation.workflow import TASK_METRICS
from .model_registry import filter_model_kwargs, get_model_class, instantiate_candidate


def compute_metrics(task: str, prediction_results: dict, test_set: str, metrics_list: list) -> dict:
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
        from .evaluation.ground_truth import load_imputation_ground_truth
        from .evaluation.regression import evaluate_imputation_forecasting

        return evaluate_imputation_forecasting(
            task, prediction_results, load_imputation_ground_truth(test_set), [name.lower() for name in metrics_list]
        )

    if task == "classification":
        from .evaluation.classification import evaluate_classification
        from .evaluation.ground_truth import load_imputation_ground_truth

        return evaluate_classification(
            prediction_results, load_imputation_ground_truth(test_set), [name.lower() for name in metrics_list]
        )

    if task in ("clustering", "anomaly_detection"):
        from .evaluation.anomaly import evaluate_anomaly
        from .evaluation.clustering import evaluate_clustering
        from .evaluation.ground_truth import load_imputation_ground_truth

        evaluator = evaluate_clustering if task == "clustering" else evaluate_anomaly
        return evaluator(prediction_results, load_imputation_ground_truth(test_set), [m.lower() for m in metrics_list])
    from ...utils.logging import logger as _logger

    _logger.warning(f"Metric computation not implemented for task '{task}'. Returning empty metrics.")

    return metrics


def write_benchmark_results(output_path: str, task: str, all_results: dict, *, display=None):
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
    save_json(output_path, output, "result", display=display)

    from ...utils.logging import logger

    logger.info(f"Benchmark results saved to {output_path}")


def resolve_output_path(config_path: str, configured_output: str | None, cli_output: str | None) -> str | None:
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
        raise refusal(
            click.BadParameter(
                "output paths from a benchmark config must stay within the config directory; "
                "use --output to explicitly write elsewhere",
                param_hint="output",
            ),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "output", "check": "path_boundary"},
        ) from exc
    return str(candidate)


def validate_benchmark_config(config_path: str):
    """Validate the benchmark configuration before running."""
    _validate(load_config(config_path, "benchmark"))


def _validate(cfg):
    benchmark_fields(cfg)
    task = cfg["task"]
    if task in TASK_METRICS:
        valid = TASK_METRICS[task]
        if task == "clustering":
            valid = [*valid, "silhouette", "chs", "dbs"]
        for metric in cfg.get("metrics", []):
            if metric.lower() not in valid:
                bad("metrics", f"Unknown metric '{metric}' for {task}. Choose from {valid}.")
    models = cfg["models"]
    if len({entry["name"] for entry in models}) != len(models):
        bad("models[].name", "Candidate names must be unique. List each models[].name once in --config.")

    # Validate that all model classes can be resolved
    for model_entry in models:
        get_model_class(task, model_entry["name"])


def run_benchmark(config, device, seed, output, artifacts_dir):
    """Run the requested benchmark and return its results and output path."""
    from ...utils.logging import logger
    from ...utils.random import set_random_seed

    # Load config and merge CLI overrides
    cfg = load_config(config, "benchmark")
    output_path = resolve_output_path(config, cfg.get("output"), output)
    _validate(cfg)
    cfg = merge_config_with_overrides(cfg, {"device": device, "seed": seed})

    task = cfg["task"]
    models_cfg = cfg["models"]
    data_cfg = cfg["data"]
    defaults = ["mse", "mae"] if task in ("imputation", "forecasting") else TASK_METRICS.get(task, [])
    metrics_list = cfg.get("metrics", defaults)
    resolved_device = cfg.get("device")
    resolved_seed = cfg.get("seed", 2024)

    # Set random seed
    set_random_seed(resolved_seed)
    logger.info(f"Random seed set to {resolved_seed}")

    logger.info(f"Benchmark starting — task: {task}, models: {[m['name'] for m in models_cfg]}")

    # Load data paths
    train_set = data_cfg["train_set"]
    val_set = data_cfg.get("val_set")
    test_set = data_cfg["test_set"]

    for path in (train_set, val_set, test_set):
        if path is not None and Path(path).is_file():
            check_h5(path, dataset=True)

    # Collect results for each model
    all_results = {}
    failures = {}
    artifact_root = Path(artifacts_dir or cfg["artifacts_dir"]) if artifacts_dir or cfg.get("artifacts_dir") else None
    if artifact_root:
        artifact_root.mkdir(parents=True, exist_ok=False)

    for index, model_entry in enumerate(models_cfg):
        model_name = model_entry["name"]
        model_params = model_entry.get("params", {})

        # Resolve model class
        model_class = get_model_class(task, model_name)

        # Build kwargs: merge model params with device override
        kwargs = dict(model_params)
        if resolved_device is not None:
            kwargs["device"] = resolved_device

        kwargs = filter_model_kwargs(model_class, kwargs)

        try:
            check_constructor(model_class, kwargs, f"models[{index}].params")
            model = instantiate_candidate(model_class, kwargs)
            from ...base import BaseNNModel

            if task != "imputation" or isinstance(model, BaseNNModel):
                logger.info(f"Training model {model_name}...")
                log_dir = artifact_root or Path(output_path or config).parent
                with training_log(log_dir), checkpoints(model_name):
                    model.fit(train_set=train_set, val_set=val_set)
            logger.info(f"Predicting with model {model_name}...")
            results = model.predict(test_set)
            model_metrics = compute_metrics(task, results, test_set, metrics_list)
            if artifact_root:
                candidate = artifact_root / model_name
                candidate.mkdir()
                # Resolve simple constructor defaults, retaining version-bound class defaults for objects.
                effective = {
                    key: value.default
                    for key, value in inspect.signature(model_class.__init__).parameters.items()
                    if key != "self"
                    and value.default is not inspect.Parameter.empty
                    and isinstance(value.default, (str, int, float, bool, type(None)))
                }
                effective.update(kwargs)
                settings = {"name": model_name, "task": task, "params": effective, "seed": resolved_seed}
                save_json(candidate / "config.json", settings, "config", model_name)
                predictions(results, candidate / "predictions.h5", test_set, model=model_name)
                save_json(candidate / "metrics.json", model_metrics, "metrics", model_name, allow_nan=False)
                if isinstance(model, BaseNNModel):
                    with checkpoints(model_name, expected=candidate / "model.pypots"):
                        model.save(str(candidate / "model.pypots"))
                    if not (candidate / "model.pypots").is_file():
                        raise RuntimeError(f"Model checkpoint was not saved. Inspect write access to {candidate}.")
            all_results[model_name] = model_metrics
            logger.info(f"Model {model_name} metrics: {model_metrics}")
        except Exception as error:
            if not artifact_root:
                raise
            candidate_failed(model_name)
            failures[model_name] = {"type": type(error).__name__, "message": str(error)}
            logger.error(f"Candidate {model_name} failed: {error}")
        if artifact_root:
            save_json(artifact_root / "failures.json", failures, "failure")
            write_benchmark_results(str(artifact_root / "results.json"), task, all_results)

    benchmark(task, resolved_seed, models_cfg, all_results, failures)
    return task, all_results, metrics_list, output_path
