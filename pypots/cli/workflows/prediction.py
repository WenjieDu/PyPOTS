"""Load a trained model and generate prediction arrays."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
import math

import click

from pypots.utils.refusals import refusal

from ..training_records import check_h5, check_model
from ..training_records import config as load_config
from .composition import resolve_model_spec
from .model_registry import get_model_class, load_user_model_class


def _check_binding(test_set, file_type):
    """Check the test set's recorded binding after the options, before a model is restored or run."""
    if file_type == "hdf5":
        check_h5(test_set, dataset=True)


def _prediction_options(detector, threshold, return_scores):
    if not detector:
        if threshold is not None or return_scores:
            raise refusal(
                click.UsageError("--threshold and --return-scores require anomaly detection."),
                "PREDICTION_OPTIONS_INVALID",
                variant="remove",
            )
        return {}
    if threshold is None and not return_scores:
        raise refusal(
            click.UsageError("Saved detectors lack training scores. Pass --threshold or --return-scores."),
            "PREDICTION_OPTIONS_INVALID",
            variant="choose",
        )
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        raise refusal(
            click.UsageError("--threshold must be finite and nonnegative."),
            "PREDICTION_OPTIONS_INVALID",
            variant="finite",
        )
    return {"threshold": threshold, "return_scores": return_scores}


def predict_model(
    model_path,
    test_set,
    config,
    task,
    model,
    model_spec,
    model_class_ref,
    device,
    file_type,
    *,
    trusted_legacy=False,
    threshold=None,
    return_scores=False,
):
    """Restore a model and return its results for the given data."""
    from ...utils.logging import logger

    if all(value is None for value in (config, task, model, model_spec, model_class_ref)):
        # A self-describing artifact carries its own constructor; restore it without a configuration.
        if trusted_legacy:
            raise click.ClickException("Trusted legacy prediction requires --config or explicit --task and --model.")
        _check_binding(test_set, file_type)
        check_model(model_path, trusted_legacy)
        from ... import load_model
        from ...anomaly_detection.base import BaseDetector, BaseNNDetector

        try:
            model_instance = load_model(model_path, device=device or "cpu")
        except (ValueError, OSError) as error:
            raise click.ClickException(str(error)) from error
        options = _prediction_options(
            isinstance(model_instance, (BaseDetector, BaseNNDetector)), threshold, return_scores
        )
        logger.info(f"Running prediction on '{test_set}' (file_type={file_type})...")
        return model_instance.predict(test_set, file_type=file_type, **options)

    # Load config if provided
    cfg = {}
    if config is not None:
        cfg = load_config(config, "predict")

    # Resolve task and model name from config or CLI args
    resolved_task = task or cfg.get("task")
    options = _prediction_options(resolved_task == "anomaly_detection", threshold, return_scores)
    model_config = cfg.get("model", {})
    model_name = model or model_config.get("name")
    if model_class_ref is not None:
        if model_spec is not None or model_name is not None:
            error = click.UsageError(
                "--model-class cannot be combined with those options. "
                "To use --model-class, drop --model and --model-spec and remove model.name from --config."
            )
            if model_spec is not None or model is not None:
                raise error
            raise refusal(
                error,
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "model.name", "check": "exclusive_class"},
            )
        model_class = load_user_model_class(
            model_class_ref, resolved_task, configured_task=config is not None and task is None
        )
        model_kwargs = dict(model_config)
    elif model_spec is not None:
        model_class, model_kwargs = resolve_model_spec(
            model_spec, resolved_task, model_name, model_config, explicit_model=model is not None
        )
    else:
        assert resolved_task is not None, "Task must be specified via --task or in the config file"
        assert model_name is not None, "Model name must be specified via --model or in the config file (model.name)"
        logger.info(f"Resolving model class '{model_name}' for task '{resolved_task}'...")
        model_class = get_model_class(resolved_task, model_name)
        model_kwargs = {k: v for k, v in model_config.items() if k != "name"}

    # Apply training params that are part of model constructor
    training_config = cfg.get("training", {})
    for key in ["epochs", "batch_size", "patience", "saving_path", "model_saving_strategy", "verbose"]:
        if key in training_config:
            model_kwargs[key] = training_config[key]

    # Apply device
    resolved_device = device or cfg.get("device")
    if resolved_device is not None:
        model_kwargs["device"] = resolved_device

    # Filter kwargs to only those accepted by the model's __init__
    sig = inspect.signature(model_class.__init__)
    accepted_params = set(sig.parameters.keys()) - {"self"}
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_keyword:
        model_kwargs = {k: v for k, v in model_kwargs.items() if k in accepted_params}

    _check_binding(test_set, file_type)
    check_model(model_path, trusted_legacy)
    logger.info(f"Instantiating {model_class.__name__} for loading...")
    if model_spec is None:
        model_instance = model_class(**model_kwargs)

    # Restore the trained model from disk
    logger.info(f"Loading model from '{model_path}'...")
    try:
        if model_spec is not None:
            from ...compose import load_composed

            model_instance = load_composed(model_path, expected_spec=model_kwargs.pop("spec"), **model_kwargs)
        else:
            model_instance.load(model_path, trusted_legacy=trusted_legacy)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        if model_spec is not None:
            raise click.ClickException(str(error)) from error
        raise

    # Run prediction
    logger.info(f"Running prediction on '{test_set}' (file_type={file_type})...")
    try:
        results = model_instance.predict(test_set, file_type=file_type, **options)
    except (OSError, ValueError) as error:
        if model_spec is not None:
            raise click.ClickException(str(error)) from error
        raise
    return results
