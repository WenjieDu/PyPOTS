"""CLI command for backtest status."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..agent_contract import CommandError, machine_requested
from ..workflows.backtest_presentation import echo_json
from .options import JSON_OPTION, RUN_OPTION


@click.command(help="Show selection progress without reading training logs")
@RUN_OPTION
@JSON_OPTION
def status(output, json_output):
    json_output = json_output or machine_requested()
    try:
        from ...forecasting.backtest.status import run_status

        result = run_status(output)
    except (ValueError, OSError, KeyError) as error:
        raise CommandError(
            str(error), code="PYPOTS_STATE", target="--run", fix="Inspect the saved run and its receipts."
        ) from error
    if json_output:
        echo_json(result)
        return
    click.echo(f"{result['status']} — {result['done']} done, {result['remaining']} remaining")
    click.echo(f"Current candidate: {result['current_candidate'] or '-'}  Epoch: {result['epoch'] or '-'}")
    click.echo(f"Elapsed: {result['elapsed_seconds']:.2f} s  Budget: {result['budget_seconds'] or '-'} s")
    error = result["last_error"]
    click.echo(f"Last error: {error['method']} — {error['message']}" if error else "Last error: -")
