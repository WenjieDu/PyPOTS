"""CLI command for backtest show."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import shlex

import click

from ..agent_contract import machine_requested, record_error
from ..workflows.backtest_presentation import GUIDANCE, SECTIONS, echo_json, show_run, table
from .options import JSON_OPTION, RUN_OPTION
from .recovery import run_args, show_notice


@click.command(help="Read a compact section of saved backtest results")
@RUN_OPTION
@click.option("--section", type=click.Choice(SECTIONS), default="summary", show_default=True)
@click.option("--offset", type=click.IntRange(min=0), default=0, help="Start the next page at this row offset")
@JSON_OPTION
def show(output, section, offset, json_output):
    json_output = json_output or machine_requested()
    try:
        result = show_run(output, section, offset)
        attempts = result.get("test_attempts")
        notice = None if json_output else show_notice(attempts)
    except (ValueError, OSError, KeyError) as error:
        raise record_error(error, target="--run", fix="Pass a valid saved backtest run.") from error
    if json_output:
        echo_json(result)
    elif section == "summary" or section in GUIDANCE:
        if section == "summary":
            budget = result["budget"]
            click.echo(f"{result['status']} — {result['selected_method']}")
            click.echo(f"Budget used {budget['budget_used_seconds']:.2f} / {budget['budget_seconds']:g} s")
        for key, value in result["next_steps"].items():
            if key == "inconclusive_candidates":
                for row in value:
                    click.echo(f"{row['method']}  {row.get('message', '')}\n{row.get('command', '')}".rstrip())
            elif key == "untried_eligible_models":
                for row in value:
                    click.echo(f"{row['method']}  untried, estimated {row['estimated_seconds']:.3g} s")
            else:
                click.echo(f"{key}: {value}")
    elif result.get("status") == "not_tested":
        if not notice:
            click.echo("No completed test receipt.")
            command = ["pypots-cli", "backtest", "test", *run_args(output)]
            if attempts and attempts[-1]["status"] == "failed":
                settings = attempts[-1]["bootstrap"]
                command.extend(["--retry", "--bootstrap", str(settings["replicates"])])
                if settings["block"] is not None:
                    command.extend(["--block", str(settings["block"])])
            click.echo(shlex.join(command))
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
    if notice:
        click.echo(notice)
