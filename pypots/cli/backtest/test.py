"""CLI command for backtest test."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout

import click

from ..agent_contract import machine_requested, record_error
from ..workflows.backtest_presentation import echo_json, show_command
from .options import EXPLORATORY, EXPLORATORY_REASON, JSON_OPTION, RETRY, RUN_OPTION, test_mode


@click.command(name="test", help="Evaluate the frozen selection and baselines on test")
@RUN_OPTION
@click.option("--bootstrap", "replicates", type=click.IntRange(min=1), default=1000, show_default=True)
@click.option(
    "--block",
    help="Moving block duration or positive origin count. Default: the larger of the forecast horizon in origins and "
    "the cube root of the test span, rounded up to whole seasonal periods when 20 blocks still fit",
)
@RETRY
@EXPLORATORY
@EXPLORATORY_REASON
@JSON_OPTION
@click.pass_context
def test(ctx, output, replicates, block, retry, exploratory, reason, json_output):
    json_output = json_output or machine_requested()
    try:
        with redirect_stdout(sys.stderr):
            from ...forecasting.backtest.heldout import test_run

            result = test_run(
                output,
                replicates,
                block,
                command=ctx.meta["backtest_command"],
                mode=test_mode(retry, exploratory, reason),
                reason=reason,
            )
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        raise record_error(error, target="--run", fix="Inspect the saved run and its receipts.") from error
    test_path = result.pop("test_path")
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
                "paths": {"test": test_path},
                **(
                    {}
                    if exploratory
                    else {"next_steps": {"show_section": "test", "command": show_command(output, "test")}}
                ),
            }
        )
    else:
        click.echo(f"{result['status']} — {result['selected_method']}")
        for name, value in result["metrics"].items():
            click.echo(f"{name}: {value:.6g}")
        click.echo(test_path if exploratory else show_command(output, "test"))
