"""Read-only CLI queries for composable block contracts."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import click

from .agent_contract import CommandError, machine_requested, publish
from .model_payloads import block_contract


@click.group(name="block", help="List and describe composable neural network blocks")
def block():
    """Query the packaged block catalog."""


@block.command(name="list", help="List available blocks, optionally filtered by task")
@click.option("--task", help="Include only blocks that cover this task")
@click.option("--json", "json_output", is_flag=True, help="Emit a JSON array")
def block_list(task, json_output):
    json_output = json_output or machine_requested()
    from ..nn.blocks import list_blocks

    entries = list_blocks(task)
    if json_output:
        if machine_requested():
            for entry in entries:
                entry["block"] = entry.pop("name")
            publish({"blocks": entries})
        else:
            click.echo(json.dumps(entries, allow_nan=False))
    elif not entries:
        click.echo("No blocks match this task.")
    else:
        for entry in entries:
            click.echo(f"{entry['name']} ({', '.join(entry['tasks'])})  {entry['summary']}")


@block.command(name="describe", help="Show the full contract for one block")
@click.argument("name")
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
@click.pass_context
def block_describe(ctx, name, json_output):
    json_output = json_output or machine_requested()
    from ..nn.blocks import get_block

    try:
        entry = get_block(name)
    except KeyError as error:
        if machine_requested():
            raise CommandError(
                error.args[0], category="USAGE", target="NAME", fix="Run pypots-cli block list --json."
            ) from error
        if not json_output:
            raise click.UsageError(error.args[0]) from error
        click.echo(json.dumps({"error": error.args[0]}))
        ctx.exit(2)
    if machine_requested():
        publish(block_contract(entry))
    else:
        click.echo(json.dumps(entry, indent=None if json_output else 2, allow_nan=False))


@block.command(name="coverage", help="Report which nn.modules classes are catalogued, excluded or not yet triaged")
@click.option("--json", "json_output", is_flag=True, help="Emit a compact JSON object")
def block_coverage(json_output):
    json_output = json_output or machine_requested()
    from ..nn.blocks.inventory import coverage

    report = coverage()
    if json_output:
        if machine_requested():
            for key, field in (("catalogued", "block"), ("excluded", "reason")):
                report[key] = [{"module_class": k, field: v} for k, v in report[key].items()]
            publish(report)
        else:
            click.echo(json.dumps(report, allow_nan=False))
        return
    counts = report["counts"]
    click.echo(
        f"{counts['total']} module classes: {counts['catalogued']} catalogued, {counts['excluded']} excluded, "
        f"{counts['pending']} pending, {counts['unaccounted']} unaccounted"
    )
    for key, reason in report["excluded"].items():
        click.echo(f"  excluded {key}: {reason}")
