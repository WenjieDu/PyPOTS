"""CLI command for backtest verify."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout

import click

from ..agent_contract import CommandError, machine_requested
from ..workflows.backtest_presentation import echo_json, show_command
from .options import JSON_OPTION, RUN_OPTION


@click.command(name="verify", help="Verify backtest hashes and recompute reported metrics")
@RUN_OPTION
@JSON_OPTION
def verify(output, json_output):
    json_output = json_output or machine_requested()
    try:
        with redirect_stdout(sys.stderr):
            from ...forecasting.backtest.verification import verify_run

            result = verify_run(output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise CommandError(
            str(error), code="PYPOTS_STATE", target="--run", fix="Inspect the saved run and its receipts."
        ) from error
    section = "test" if result["test"] else "validation"
    if json_output:
        echo_json(
            {
                **result,
                "paths": {"manifest": str(output.resolve() / "manifest.json")},
                "next_steps": {"show_section": section, "command": show_command(output, section)},
            }
        )
    else:
        click.echo(f"Verified {result['artifacts']} artifacts and forecast metrics.")
