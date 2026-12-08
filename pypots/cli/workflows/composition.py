"""Read and validate composed-model specifications."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import click

from pypots.utils.refusals import refusal


def read_spec(path):
    """Read a model specification file, which must hold a JSON object."""
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:  # also UnicodeDecodeError
        raise refusal(
            error, "CONFIGURATION_INVALID", variant="correct", details={"field": "model_spec", "check": "decode"}
        )
    if not isinstance(spec, dict):
        raise refusal(
            ValueError("A model specification must be a JSON object."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "model_spec", "check": "mapping"},
        )
    return spec


def resolve_model_spec(path, task, model_name, model_config, *, explicit_model=False):
    """Resolve a composition spec as the exclusive source of model architecture."""
    if model_name is not None or model_config:
        error = click.UsageError("To use --model-spec, drop --model and remove the model section from --config.")
        if explicit_model:
            raise error
        raise refusal(
            error, "CONFIGURATION_INVALID", variant="correct", details={"field": "model", "check": "exclusive_spec"}
        )

    from ...compose import validate_spec

    try:
        spec = read_spec(path)
        validate_spec(spec)
    except (OSError, ValueError) as error:
        if getattr(error, "reason", None):
            raise  # already a typed refusal
        raise click.ClickException(str(error)) from error
    if task not in (None, spec["task"]):
        raise refusal(
            click.UsageError(
                f"--model-spec describes a {spec['task']} model. Set --task {spec['task']} or use a {task} spec."
            ),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "task", "check": "spec_task"},
        )
    from ...compose.model import _composed_class

    return _composed_class(spec["task"]), {"spec": spec}
