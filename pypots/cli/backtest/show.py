"""CLI command for backtest show."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import shlex

import click

from ..agent_contract import CommandError, machine_requested
from ..workflows.backtest_presentation import SECTIONS, echo_json, show_run, table
from .options import JSON_OPTION, RUN_OPTION


@click.command(help="Read a compact section of saved backtest results")
@RUN_OPTION
@click.option("--section", type=click.Choice(SECTIONS), default="summary", show_default=True)
@click.option("--offset", type=click.IntRange(min=0), default=0, help="Start the next page at this row offset")
@JSON_OPTION
def show(output, section, offset, json_output):
    json_output = json_output or machine_requested()
    try:
        result = show_run(output, section, offset)
    except (ValueError, OSError, KeyError) as error:
        raise CommandError(
            str(error), code="PYPOTS_STATE", target="--run", fix="Pass a valid saved backtest run."
        ) from error
    if result.get("status") == "not_tested":
        result["next_steps"] = {
            "command": shlex.join(["pypots-cli", "backtest", "test", "--run", str(output)]),
        }
    if json_output:
        echo_json(result)
    elif section == "summary":
        budget = result["budget"]
        click.echo(f"{result['status']} — {result['selected_method']}")
        click.echo(f"Budget used {budget['budget_seconds_used']:.2f} / {budget['budget_seconds']:g} s")
        for key, value in result["next_steps"].items():
            if key == "inconclusive_candidates":
                for row in value:
                    click.echo(f"{row['method']}  {row['message']}\n{row['command']}")
            elif key == "untried_eligible_models":
                for row in value:
                    click.echo(f"{row['method']}  untried, estimated {row['estimated_seconds']:.3g} s")
            else:
                click.echo(f"{key}: {value}")
    elif result.get("status") == "not_tested":
        click.echo("No completed test receipt.")
        click.echo(result["next_steps"]["command"])
    else:
        click.echo(table(section, result["rows"]))
        if section == "validation":
            for row in result["rows"]:
                if row.get("message"):
                    click.echo(f"{row['method']}: {row['message']}")
        if "comparisons" in result:
            click.echo("\n" + table("comparisons", result["comparisons"]))
        if "csv" in result:
            click.echo(f"All {result['total']} rows: {result['csv']}")
        if result.get("next_offset") is not None:
            click.echo(f"Next page: --offset {result['next_offset']} ({result['total']} rows total)")
