"""CLI command for backtest status."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from .options import _JSON, _RUN
from .presentation import _json


@click.command(help="Show selection progress without reading training logs")
@_RUN
@_JSON
def status(output, json_output):
    try:
        from ...forecasting.backtest.status import run_status

        result = run_status(output)
    except (ValueError, OSError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        _json(result)
        return
    click.echo(f"{result['status']} — {result['done']} done, {result['remaining']} remaining")
    click.echo(f"Current candidate: {result['current_candidate'] or '-'}  Epoch: {result['epoch'] or '-'}")
    click.echo(f"Elapsed: {result['elapsed_seconds']:.2f} s  Budget: {result['budget_seconds'] or '-'} s")
    error = result["last_error"]
    click.echo(f"Last error: {error['method']} — {error['message']}" if error else "Last error: -")
