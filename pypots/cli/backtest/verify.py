"""CLI command for backtest verify."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout

import click

from ..agent_contract import machine_requested, verifier_error
from ..workflows.backtest_presentation import echo_json
from .options import JSON_OPTION, RUN_OPTION


@click.command(name="verify", help="Verify backtest hashes and recompute reported metrics")
@RUN_OPTION
@JSON_OPTION
def verify(output, json_output):
    json_output = json_output or machine_requested()
    try:
        with redirect_stdout(sys.stderr):
            from ...forecasting.backtest.verification import verify_run
            from .payloads import settle_run

            settle_run(output)
            result = verify_run(output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise verifier_error(error) from error
    if json_output:
        echo_json({**result, "paths": {"manifest": str(output.resolve() / "manifest.json")}})
    else:
        click.echo(f"Verified {result['artifacts']} artifacts and forecast metrics.")
