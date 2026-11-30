"""CLI validation and schema queries for declarative forecasters."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import click

_SPEC_PATH = click.Path(exists=True, dir_okay=False, path_type=Path)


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


@click.group(name="compose", help="Validate and describe declarative model specs")
def compose():
    """Inspect forecasting and imputation composition specs."""


@compose.command(name="validate", help="Check a forecasting or imputation spec before building the model")
@click.argument("spec_path", type=_SPEC_PATH)
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
@click.option("--count-params", is_flag=True, help="Build blocks after validation to count parameters")
@click.pass_context
def compose_validate(ctx, spec_path, json_output, count_params):
    from ..compose import validate_spec

    try:
        report = validate_spec(_read_spec(spec_path), count_params=count_params)
    except (OSError, ValueError) as error:
        if not json_output:
            raise click.ClickException(str(error)) from error
        click.echo(json.dumps({"valid": False, "error": str(error)}))
        ctx.exit(1)
    click.echo(json.dumps(report, indent=None if json_output else 2, allow_nan=False))


@compose.command(name="schema", help="Show the JSON Schema for forecasting or imputation specs")
@click.option(
    "--task",
    default="forecasting",
    type=click.Choice(["forecasting", "imputation"]),
    help="Spec task (default forecasting)",
)
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
def compose_schema(task, json_output):
    from ..compose import spec_json_schema

    click.echo(json.dumps(spec_json_schema(task), indent=None if json_output else 2, allow_nan=False))


@compose.command(name="profile", help="Derive the model profile a forecasting or imputation spec implies")
@click.argument("spec_path", type=_SPEC_PATH)
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
@click.pass_context
def compose_profile(ctx, spec_path, json_output):
    from ..compose import derive_profile

    try:
        profile = derive_profile(_read_spec(spec_path))
    except (OSError, ValueError) as error:
        if not json_output:
            raise click.ClickException(str(error)) from error
        click.echo(json.dumps({"status": "invalid", "error": str(error)}))
        ctx.exit(1)
    click.echo(json.dumps(profile, indent=None if json_output else 2, allow_nan=False))
