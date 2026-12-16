"""CLI commands for model composition."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import click

from ..utils.refusals import refusal
from ..utils.tsa_cli_core import encode
from .agent_contract import machine_requested, publish
from .model_payloads import capabilities, graph, observed
from .workflows.composition import read_spec, resolve_model_spec

__all__ = [
    "SPEC_PATH",
    "compose",
    "compose_profile",
    "compose_schema",
    "compose_validate",
    "resolve_model_spec",
]

SPEC_PATH = click.Path(exists=True, dir_okay=False, path_type=Path)
_SPEC_PATH = SPEC_PATH
_read_spec = read_spec


@click.group(name="compose", help="Validate and describe declarative model specs")
def compose():
    """Inspect forecasting, imputation, and classification composition specs."""


@compose.command(
    name="validate",
    help="Check a forecasting, imputation, or classification spec before building the model",
    short_help="Validate a model specification",
)
@click.argument("spec_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
@click.option("--count-params", is_flag=True, help="Build blocks after validation to count parameters")
@click.pass_context
def compose_validate(ctx, spec_path, json_output, count_params):
    from ..compose import validate_spec

    try:
        report = validate_spec(read_spec(Path(spec_path), strict=True), count_params=count_params)
    except (OSError, ValueError) as error:
        if machine_requested():
            if getattr(error, "reason", None):
                raise  # already a typed refusal
            raise refusal(
                error,
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "model_spec", "check": "composition"},
            )
        if not json_output:
            raise click.ClickException(str(error)) from error
        click.echo(json.dumps({"valid": False, "error": str(error)}))
        ctx.exit(1)
    if machine_requested():
        publish(graph(report, spec_path))
    else:
        click.echo(json.dumps(report, indent=None if json_output else 2, allow_nan=False))


@compose.command(
    name="schema",
    help="Show the JSON Schema for forecasting, imputation, or classification specs",
    short_help="Show the model specification schema",
)
@click.option(
    "--task",
    default="forecasting",
    type=click.Choice(["forecasting", "imputation", "classification"]),
    help="Spec task (default forecasting)",
)
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
def compose_schema(task, json_output):
    from ..compose import spec_json_schema

    schema = spec_json_schema(task)
    if machine_requested():
        publish(
            {"task": task, "spec_version": schema["properties"]["spec_version"]["const"], "schema_json": encode(schema)}
        )
    else:
        click.echo(json.dumps(schema, indent=None if json_output else 2, allow_nan=False))


@compose.command(
    name="profile",
    help="Derive capabilities from a forecasting, imputation, or classification spec",
    short_help="Derive model capabilities from a spec",
)
@click.argument("spec_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
@click.pass_context
def compose_profile(ctx, spec_path, json_output):
    from ..compose import derive_profile

    try:
        profile = derive_profile(read_spec(Path(spec_path), strict=True))
    except (OSError, ValueError) as error:
        if machine_requested():
            if getattr(error, "reason", None):
                raise  # already a typed refusal
            raise refusal(
                error,
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "model_spec", "check": "composition"},
            )
        if not json_output:
            raise click.ClickException(str(error)) from error
        click.echo(json.dumps({"status": "invalid", "error": str(error)}))
        ctx.exit(1)
    if machine_requested():
        profile["capabilities"] = capabilities(profile["capabilities"])
        publish({**profile, "artifacts": [observed(spec_path, "input")]})
    else:
        click.echo(json.dumps(profile, indent=None if json_output else 2, allow_nan=False))
