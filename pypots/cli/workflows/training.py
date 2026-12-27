"""Resolve configuration and train a PyPOTS model."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
from pathlib import Path

import click

from pypots.utils._model_registry import check_constructor
from pypots.utils.refusals import refusal

from ..agent_contract import publish
from ..base import training_log
from ..training_payloads import checkpoints, identity
from ..training_records import bad, check_h5, require_model
from ..training_records import config as load_config
from .composition import resolve_model_spec
from .configuration import merge_config_with_overrides
from .model_registry import get_optimizer_class, load_user_model_class


def run_training(
    config,
    task,
    model,
    model_spec,
    model_class_ref,
    train_set,
    val_set,
    epochs,
    batch_size,
    device,
    saving_path,
    seed,
    *,
    get_model_class,
):
    """Resolve and train the model through the native PyPOTS API."""
    from ...utils.logging import logger

    # Step 1: Load configuration from file
    if config is None and model_spec is None and model_class_ref is None:
        raise click.UsageError("Missing option '--config'.")
    cfg = load_config(config, "train") if config is not None else {}
    if config is not None:
        logger.info(f"Loaded configuration from '{config}'")

    # Step 2: Merge CLI overrides into the config
    cfg = merge_config_with_overrides(cfg, {"task": task, "device": device, "seed": seed})

    # Step 3: Set random seed if provided
    seed_val = cfg.get("seed", None)
    if seed_val is not None:
        from ...utils.random import set_random_seed

        set_random_seed(seed_val)
        logger.info(f"Random seed set to {seed_val}")

    # Step 4: Resolve task and model name
    resolved_task = cfg.get("task")
    model_config = cfg.get("model", {})
    model_name = model if model is not None else model_config.get("name")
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
        model_name, model_kwargs = model_class.__name__, dict(model_config)
    elif model_spec is not None:
        model_class, model_kwargs = resolve_model_spec(
            model_spec, resolved_task, model_name, model_config, explicit_model=model is not None
        )
        resolved_task, model_name = model_kwargs["spec"]["task"], model_class.__name__
    else:
        require_model(resolved_task, model_name)
        logger.info(f"Resolving model class: task='{resolved_task}', model='{model_name}'")
        model_class = get_model_class(resolved_task, model_name)
        model_kwargs = {k: v for k, v in model_config.items() if k != "name"}

    # Step 5: Resolve optimizer if configured
    training_config = cfg.get("training", {})
    optimizer_config = training_config.get("optimizer", None)
    optimizer = None
    if optimizer_config is not None:
        optimizer_name = optimizer_config.get("name", "Adam")
        optimizer_cls = get_optimizer_class(optimizer_name)
        # Extract optimizer kwargs (everything except 'name')
        optimizer_kwargs = {k: v for k, v in optimizer_config.items() if k != "name"}
        optimizer = optimizer_cls(**optimizer_kwargs)
        logger.info(f"Using optimizer: {optimizer_name}")

    # Step 6: Build model constructor kwargs from config
    # Apply training params
    training_key_mapping = [
        "epochs",
        "batch_size",
        "patience",
        "saving_path",
        "model_saving_strategy",
        "verbose",
    ]
    for key in training_key_mapping:
        if key in training_config:
            model_kwargs[key] = training_config[key]

    # Apply CLI overrides for training params
    if epochs is not None:
        model_kwargs["epochs"] = epochs
    if batch_size is not None:
        model_kwargs["batch_size"] = batch_size
    if saving_path is not None:
        model_kwargs["saving_path"] = saving_path

    # Set device
    resolved_device = cfg.get("device", None)
    if resolved_device is not None:
        model_kwargs["device"] = resolved_device

    # Set optimizer
    if optimizer is not None:
        model_kwargs["optimizer"] = optimizer

    # Step 7: Filter kwargs to only those accepted by the model's __init__
    sig = inspect.signature(model_class.__init__)
    accepted_params = set(sig.parameters.keys()) - {"self"}
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_keyword:
        filtered_kwargs = {k: v for k, v in model_kwargs.items() if k in accepted_params}
        skipped = set(model_kwargs.keys()) - set(filtered_kwargs.keys())
        if skipped:
            logger.warning(f"Skipping parameters not accepted by {model_name}: {skipped}")
        model_kwargs = filtered_kwargs

    # Step 8: Instantiate the model
    logger.info(f"Instantiating model '{model_name}'...")
    try:
        if model_class_ref is None and model_spec is None:
            check_constructor(model_class, model_kwargs)
        model_instance = model_class(**model_kwargs)
    except (OSError, ValueError) as error:
        if model_spec is not None:
            raise click.ClickException(str(error)) from error
        raise

    # Step 9: Determine train_set and val_set
    data_config = cfg.get("data", {})
    resolved_train_set = train_set if train_set is not None else data_config.get("train_set")
    resolved_val_set = val_set if val_set is not None else data_config.get("val_set", None)
    if model_spec is not None and resolved_train_set is None:
        error = click.UsageError("--model-spec requires training data via --train_set or data.train_set in --config")
        if config is None:
            raise error
        raise refusal(
            error, "CONFIGURATION_INVALID", variant="correct", details={"field": "data.train_set", "check": "required"}
        )
    if resolved_train_set is None:
        bad("data.train_set", "Provide data.train_set in the config file or use --train_set.")

    check_h5(resolved_train_set, dataset=True)
    if resolved_val_set is not None:
        check_h5(resolved_val_set, dataset=True)

    # Step 10: Train the model
    log_directory = model_kwargs.get("saving_path")
    if not log_directory:
        log_directory = Path(config).parent if config is not None else saving_path
        if not log_directory:
            raise click.UsageError("Provide --saving_path when training without --config.")
    logger.info(f"Starting training with train_set='{resolved_train_set}', val_set='{resolved_val_set}'")
    try:
        with training_log(log_directory), checkpoints():
            model_instance.fit(train_set=resolved_train_set, val_set=resolved_val_set)
    except (OSError, ValueError) as error:
        if model_spec is not None:
            raise click.ClickException(str(error)) from error
        raise

    publish(identity(resolved_task, model_name, seed_val))

    # Step 11: Log success
    logger.info(f"Training complete! Model '{model_name}' for task '{resolved_task}' has been trained successfully.")
