"""Read and validate composed-model specifications."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import click


def _read_spec(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model_spec(path, task, model_name, model_config):
    """Resolve a forecasting or imputation spec as the exclusive source of model architecture."""
    if model_name is not None or model_config:
        raise click.UsageError("To use --model-spec, drop --model and remove the model section from --config.")

    from ..compose import validate_spec

    try:
        spec = _read_spec(path)
        validate_spec(spec)
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    if task not in (None, spec["task"]):
        raise click.UsageError(
            f"--model-spec describes a {spec['task']} model. Set --task {spec['task']} or use a {task} spec."
        )
    from ..compose import ComposedForecaster, ComposedImputer

    return (ComposedImputer if spec["task"] == "imputation" else ComposedForecaster), {"spec": spec}
