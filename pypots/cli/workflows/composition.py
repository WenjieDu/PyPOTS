"""Read and validate composed-model specifications."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import click

from pypots.utils.refusals import refusal


def _unique_fields(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return values


def json_record(raw):
    value = json.loads(raw, object_pairs_hook=_unique_fields)
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return value


def read_spec(path, *, strict=False):
    """Read a model specification file, which must hold a JSON object."""
    try:
        raw = path.read_text(encoding="utf-8")
        spec = json_record(raw) if strict else json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise refusal(
            ValueError("Invalid model_spec JSON. Check duplicate fields, text and finite literals.")
            if strict
            else error,
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "model_spec", "check": "decode"},
        ) from None
    if not isinstance(spec, dict):
        raise refusal(
            ValueError("A model specification must be a JSON object."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "model_spec", "check": "mapping"},
        )
    if strict and isinstance(spec.get("stages"), list):
        # Multi-port stages register only their ports in the compiler's shape table.
        ids = set()
        for index, stage in enumerate(spec["stages"]):
            if isinstance(stage, dict):
                name = stage.get("id", f"stage{index}")
                if isinstance(name, str):
                    if name in ids:
                        raise ValueError(f"stage {index}. id must be unique")
                    ids.add(name)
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
        spec = read_spec(path, strict=True)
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
