"""CLI command for backtest verify."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout

import click

from .options import _JSON, _RUN
from .presentation import _json, _show_command


@click.command(name="verify", help="Verify backtest hashes and recompute reported metrics")
@_RUN
@_JSON
def verify(output, json_output):
    try:
        with redirect_stdout(sys.stderr):
            from ...forecasting.backtest.verification import verify_run

            result = verify_run(output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise click.ClickException(str(error)) from error
    section = "test" if result["test"] else "validation"
    if json_output:
        _json(
            {
                **result,
                "paths": {"manifest": str(output.resolve() / "manifest.json")},
                "next_steps": {"show_section": section, "command": _show_command(output, section)},
            }
        )
    else:
        click.echo(f"Verified {result['artifacts']} artifacts and forecast metrics.")
