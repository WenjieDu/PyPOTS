"""CLI command for backtest test."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout

import click

from ..workflows.backtest_presentation import echo_json, show_command
from .options import JSON_OPTION, RESCORE, RESCORE_REASON, RUN_OPTION


@click.command(name="test", help="Evaluate the frozen selection and baselines on test")
@RUN_OPTION
@click.option("--bootstrap", "replicates", type=click.IntRange(min=1), default=1000, show_default=True)
@click.option("--block", default="7d", show_default=True, help="Moving block duration or positive origin count")
@RESCORE
@RESCORE_REASON
@JSON_OPTION
@click.pass_context
def test(ctx, output, replicates, block, rescore, reason, json_output):
    try:
        with redirect_stdout(sys.stderr):
            from ...forecasting.backtest.heldout import test_run

            result = test_run(
                output, replicates, block, command=ctx.meta["backtest_command"], rescore=rescore, reason=reason
            )
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        echo_json(
            {
                **result,
                "comparison": {
                    name: {
                        "skill": {key: row["skill"][key] for key in ("macro_mae", "macro_rmse")},
                        "bootstrap": {"interval_95": row["bootstrap"]["interval_95"]},
                    }
                    for name, row in result["comparison"].items()
                },
                "paths": {"test": str(output.resolve() / "test.json")},
                "next_steps": {"show_section": "test", "command": show_command(output, "test")},
            }
        )
    else:
        click.echo(f"{result['status']} — {result['selected_method']}")
        for name, value in result["metrics"].items():
            click.echo(f"{name}: {value:.6g}")
        click.echo(show_command(output, "test"))
