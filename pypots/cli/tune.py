"""CLI command for hyperparameter optimization with Optuna."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from .base import safe_print
from .workflows.model_registry import SUPPORTED_TASKS
from .workflows.optimization import (
    GAN_OPTIMIZER_PARAMETERS,
    PRUNER_MAPPING,
    SAMPLER_MAPPING,
    create_pruner,
    create_sampler,
    optimize,
    suggest_parameter,
)

# Retain the original helper imports for existing callers.
_GAN_OPTIMIZER_PARAMS = GAN_OPTIMIZER_PARAMETERS
_PRUNER_MAPPING = PRUNER_MAPPING
_SAMPLER_MAPPING = SAMPLER_MAPPING
_create_pruner = create_pruner
_create_sampler = create_sampler
_suggest_param = suggest_parameter

__all__ = [
    "GAN_OPTIMIZER_PARAMETERS",
    "PRUNER_MAPPING",
    "SAMPLER_MAPPING",
    "_GAN_OPTIMIZER_PARAMS",
    "_PRUNER_MAPPING",
    "_SAMPLER_MAPPING",
    "_create_pruner",
    "_create_sampler",
    "_suggest_param",
    "create_pruner",
    "create_sampler",
    "suggest_parameter",
    "tune",
]


def _print_results(study):
    """Print a summary of the Optuna study results.

    Parameters
    ----------
    study :
        A completed Optuna study.
    """
    from ..utils.logging import logger

    best = study.best_trial

    logger.info("=" * 70)
    logger.info("Optuna Hyperparameter Optimization Complete")
    logger.info("=" * 70)
    logger.info(f"  Best trial number : {best.number}")
    logger.info(f"  Best value        : {best.value}")
    logger.info("  Best parameters   :")
    for k, v in best.params.items():
        logger.info(f"    {k}: {v}")

    # Summary table of all trials
    trials = study.trials
    logger.info("")
    logger.info(f"  All trials ({len(trials)} total):")
    logger.info(f"  {'Trial':>6}  {'Value':>14}  {'State':<10}  Params")
    logger.info(f"  {'-' * 6}  {'-' * 14}  {'-' * 10}  {'-' * 30}")
    for t in trials:
        value_str = f"{t.value:.6f}" if t.value is not None else "N/A"
        params_str = ", ".join(f"{k}={v}" for k, v in t.params.items())
        logger.info(f"  {t.number:>6}  {value_str:>14}  {t.state.name:<10}  {params_str}")
    logger.info("=" * 70)


@click.command(name="tune", help="Run hyperparameter optimization for a PyPOTS model via Optuna")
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
def tune(config, task, model, n_trials, device):
    """Execute the hyperparameter optimization pipeline."""

    def report_progress(finished, total, console):
        safe_print(f"Finished {finished}/{total} trials", file=console, flush=True)

    study = optimize(
        config, task, model, n_trials, device, report_progress=report_progress, report_results=_print_results
    )
    best = study.best_trial
    safe_print(f"Best trial {best.number}: {best.value:g}  {best.params}")
