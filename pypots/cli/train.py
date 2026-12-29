"""CLI command to train a model."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from .compose import SPEC_PATH
from .workflows.model_registry import SUPPORTED_TASKS, get_model_class
from .workflows.training import run_training


@click.command(name="train", help="Train a PyPOTS model from a YAML/JSON configuration file")
@click.option("--config", type=click.Path(exists=True), help="Path to a YAML or JSON configuration file")
@click.option(
    "--task",
    type=click.Choice(SUPPORTED_TASKS),
    default=None,
    help="Override the task type specified in the config file",
)
@click.option("--model", default=None, type=str, help="Override the model name specified in the config file")
@click.option(
    "--model-spec",
    type=SPEC_PATH,
    help="Use a declarative forecasting, imputation, or classification spec as the model architecture",
)
@click.option(
    "--model-class",
    "model_class_ref",
    default=None,
    type=str,
    help="Train a user-written model class, FILE.py:Class or package.module:Class (imports and runs that code)",
)
@click.option("--train_set", default=None, type=str, help="Override the path to training data (H5 file)")
@click.option("--val_set", default=None, type=str, help="Override the path to validation data (H5 file)")
@click.option("--epochs", default=None, type=int, help="Override the number of training epochs")
@click.option("--batch_size", default=None, type=int, help="Override the batch size for training")
@click.option("--device", default=None, type=str, help="Override the device to use (e.g. 'cpu', 'cuda:0', 'mps')")
@click.option("--saving_path", default=None, type=str, help="Override the model saving path")
@click.option("--seed", default=None, type=int, help="Random seed for reproducibility")
def train(
    config, task, model, model_spec, model_class_ref, train_set, val_set, epochs, batch_size, device, saving_path, seed
):
    """Execute the training pipeline."""

    run_training(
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
        get_model_class=get_model_class,
    )
