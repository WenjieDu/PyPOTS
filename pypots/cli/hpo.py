"""
CLI command for hyperparameter optimization with Optuna.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pathlib import Path

import click

from .base import training_log
from .training_payloads import study
from .training_records import check_h5
from .training_records import config as load_config
from .utils import SUPPORTED_TASKS, merge_config_with_overrides


def _print_results(result):
    """Print a summary of the Optuna study results.

    Parameters
    ----------
    result :
        An HPO result.
    """
    from ..utils.logging import logger

    if result.best_trial_number is None:
        raise ValueError("No trials are completed yet.")

    logger.info("=" * 70)
    logger.info("Optuna Hyperparameter Optimization Complete")
    logger.info("=" * 70)
    logger.info(f"  Best trial number : {result.best_trial_number}")
    logger.info(f"  Best value        : {result.best_metric}")
    logger.info("  Best parameters   :")
    for k, v in result.best_params.items():
        logger.info(f"    {k}: {v}")

    # Summary table of all trials
    trials = result.trials
    logger.info("")
    logger.info(f"  All trials ({len(trials)} total):")
    logger.info(f"  {'Trial':>6}  {'Value':>14}  {'State':<10}  Params")
    logger.info(f"  {'-' * 6}  {'-' * 14}  {'-' * 10}  {'-' * 30}")
    for t in trials:
        value_str = f"{t.metric:.6f}" if t.metric is not None else "N/A"
        params_str = ", ".join(f"{k}={v}" for k, v in t.params.items())
        logger.info(f"  {t.number:>6}  {value_str:>14}  {t.status:<10}  {params_str}")
    logger.info("=" * 70)


@click.command(name="hpo", help="Run hyperparameter optimization for a PyPOTS model via Optuna")
@click.option(
    "--config", required=True, type=click.Path(exists=True), help="Path to a YAML or JSON tuning configuration file"
)
@click.option(
    "--task",
    type=click.Choice(SUPPORTED_TASKS),
    default=None,
    help="Override the task type specified in the config file",
)
@click.option("--model", default=None, type=str, help="Override the model name specified in the config file")
@click.option("--n_trials", type=int, default=None, help="Override the maximum number of tuning trials (default: 50)")
@click.option("--device", default=None, type=str, help="Override the device to use (e.g. 'cpu', 'cuda:0')")
def hpo(config, task, model, n_trials, device):
    """Execute the hyperparameter optimization pipeline."""
    from pypots.hpo import _load_optuna, optimize
    from pypots.utils.logging import logger

    optuna = _load_optuna()
    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        cfg = load_config(config, "hpo")
        logger.info(f"Loaded tuning configuration from '{config}'")
        cfg = merge_config_with_overrides(cfg, {"task": task, "device": device})

        tuner = cfg.get("tuner", {})
        model_config = cfg.get("model", {})
        model_name = model if model is not None else model_config.get("name")
        assert model_name is not None, "Model name must be specified in the config file (model.name) or via --model"
        resolved_task = cfg.get("task")
        assert resolved_task is not None, "Task type must be specified in the config file or via --task"

        training = cfg.get("training", {})
        fixed_params = {k: v for k, v in model_config.items() if k != "name"}
        for key in ("epochs", "batch_size", "patience", "saving_path", "model_saving_strategy", "verbose"):
            if key in training:
                fixed_params[key] = training[key]
        data = cfg.get("data", {})
        for key in ("train_set", "val_set"):
            if data.get(key):
                check_h5(data[key], dataset=True)
        log_directory = fixed_params.get("saving_path") or Path(config).parent
        with training_log(log_directory):
            result = optimize(
                model_name,
                task=resolved_task,
                train_set=data.get("train_set"),
                val_set=data.get("val_set"),
                search_space=cfg.get("search_space", {}),
                n_trials=n_trials if n_trials is not None else tuner.get("n_trials", 50),
                sampler=tuner.get("sampler", "TPE"),
                pruner=tuner.get("pruner"),
                direction=tuner.get("direction", "minimize"),
                fixed_params=fixed_params,
                device=cfg.get("device", "cpu"),
                seed=cfg.get("seed"),
                optimizer_config=training.get("optimizer"),
                # Keep YAML timeout checks at trial boundaries for existing CLI callers.
                _optuna_timeout=tuner.get("timeout"),
            )
        _print_results(result)
        study(result, cfg, resolved_task, model_name)
    finally:
        optuna.logging.set_verbosity(previous_verbosity)
