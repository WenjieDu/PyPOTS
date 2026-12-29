"""CLI command for backtest status."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pathlib import Path

import click

from ..agent_contract import machine_requested, record_error
from ..workflows.backtest_presentation import echo_json
from .options import JSON_OPTION, check_run_task


@click.command(help="Show selection progress without reading training logs")
@click.option(
    "--run", "output", required=True, callback=check_run_task, type=click.Path(file_okay=False, path_type=Path)
)
@JSON_OPTION
def status(output, json_output):
    json_output = json_output or machine_requested()
    try:
        from ...forecasting.backtest.status import _run_status

        result = _run_status(output, machine=json_output)
    except (ValueError, OSError, KeyError) as error:
        raise record_error(error, target="--run", fix="Inspect the saved run and its receipts.") from error
    if json_output:
        echo_json(result)
        return
    click.echo(f"{result['status']} — {result['done']} done, {result['remaining']} remaining")
    click.echo(f"Current candidate: {result['current_candidate'] or '-'}  Epoch: {result['epoch'] or '-'}")
    click.echo(f"Elapsed: {result['elapsed_seconds']:.2f} s  Budget: {result['budget_seconds'] or '-'} s")
    error = result["last_error"]
    click.echo(f"Last error: {error['method']} — {error['message']}" if error else "Last error: -")
