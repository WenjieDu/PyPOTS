"""Imputation commands for backtesting."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout
from functools import wraps
from pathlib import Path

import click

from pypots.utils.refusals import refusal

from ..agent_contract import publish, verification_failure
from ..workflows.configuration import load_config
from .options import EXPLORATORY, EXPLORATORY_REASON, RETRY, SELECT_OUTPUT, test_mode

RUN_OPTION = click.option(
    "--run", "output", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path)
)
JSON_OPTION = click.option("--json", "json_output", is_flag=True)


def imputation_command(fn):
    @wraps(fn)
    def invoke(*args, json_output=False, **kwargs):
        from ..workflows.backtest_presentation import echo_json

        try:
            with redirect_stdout(sys.stderr):
                result = fn(*args, **kwargs)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as error:
            raise click.ClickException(str(error)) from error
        if publish({"report": result} if isinstance(result, str) else result):
            return
        if json_output:
            echo_json(result)
        elif isinstance(result, str):
            click.echo(result)
        else:
            title = result["status"]
            if "selected_method" in result:
                title += f" — {result['selected_method']}"
            click.echo(title)
            for row in result.get("candidates", []):
                score = row.get("score")
                message = (
                    f"{score['pooled_standardized_mae']:.6g} pooled standardized MAE"
                    if score
                    else row.get("message", row["status"])
                )
                click.echo(f"{row['method']}  {message}")

    return invoke


@click.group(help="Compare point imputers on an AI4TS imputation plan")
def imputation():
    """Run the imputation backtest protocol."""


@imputation.command()
@click.option("--input", "source", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@SELECT_OUTPUT
@click.option("--candidates", help="Comma-separated neural models. LOCF and Mean run in both contexts.")
@click.option(
    "--configs", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="YAML/JSON model overrides"
)
@click.option("--holdout_rate", type=click.FloatRange(0, 1, min_open=True, max_open=True))
@click.option("--holdout_pattern", type=click.Choice(["natural", "points", "blocks"]), default="points")
@click.option("--block_length", type=click.IntRange(min=1))
@click.option("--bootstrap", type=click.IntRange(min=1), help="Number of paired block-bootstrap replicates")
@click.option(
    "--block",
    help="Bootstrap block duration or observation count. Default: the larger of the window length and the cube root "
    "of the test span",
)
@click.option("--context", type=click.Choice(["retrospective", "causal"]), default="retrospective")
@click.option("--delay", type=click.IntRange(min=0), default=0, help="Reporting delay in rows for causal evaluation.")
@click.option("--max_epochs", type=click.IntRange(min=1), default=20)
@click.option("--budget_seconds", type=click.FloatRange(min=0, min_open=True), default=1800)
@click.option("--device", default="cpu")
@click.option("--seed", type=click.IntRange(0, 2**32 - 1), default=2024)
@click.option("--resume", is_flag=True)
@JSON_OPTION
@click.pass_context
@imputation_command
def select(ctx, candidates, configs, holdout_rate, holdout_pattern, block_length, **options):
    from ...imputation.backtest.run import select as select_run

    return select_run(
        **options,
        candidates=tuple(name.strip() for name in candidates.split(",")) if candidates else (),
        configs=load_config(configs) if configs else None,
        holdout={"rate": holdout_rate, "pattern": holdout_pattern, "block_length": block_length},
        command=ctx.meta["backtest_command"],
    )


@imputation.command()
@RUN_OPTION
@RETRY
@EXPLORATORY
@EXPLORATORY_REASON
@JSON_OPTION
@click.pass_context
@imputation_command
def test(ctx, output, retry, exploratory, reason):
    from ...imputation.backtest.run import test_run

    return test_run(
        output, mode=test_mode(retry, exploratory, reason), reason=reason, command=ctx.meta["backtest_command"]
    )


@imputation.command()
@RUN_OPTION
@JSON_OPTION
@imputation_command
@verification_failure
def verify(output):
    from ...forecasting.backtest.artifacts import run_lock
    from ...imputation.backtest.verification import verify_run

    with run_lock(output):
        return verify_run(output)


@imputation.command()
@RUN_OPTION
@click.option("--section", type=click.Choice(["summary", "validation", "test"]), default="summary")
@JSON_OPTION
@imputation_command
def show(output, section):
    from ai4ts.evaluation.receipts import read_receipts, test_state

    selection, tested, _ = read_receipts(output, selection=section != "test", test=section != "validation")
    if section == "test":
        return {
            **(tested or {"status": "not_tested"}),
            "test_attempts": test_state(output)["attempts"],
        }
    if section == "validation":
        return selection
    return {
        "status": "tested" if tested else "selected",
        "selected_method": selection["selected_method"],
        "candidates": [{"method": row["method"], "status": row["status"]} for row in selection["candidates"]],
    }


@imputation.command()
@RUN_OPTION
@click.option("--output", "path", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--check", is_flag=True)
@imputation_command
def report(output, path, check):
    from ai4ts.evaluation.receipts import write_text

    from ...imputation.backtest.views import render_report

    if path.resolve().is_relative_to(output.resolve()):
        raise refusal(
            ValueError("Write the Markdown report outside the sealed backtest run."),
            "OUTPUT_PATH_UNSAFE",
            variant="fresh",
            message="The report destination is inside the sealed run.",
        )
    text = render_report(output)
    if check:
        from .payloads import report_check

        report_check()
        if path.read_bytes() != text.encode():
            raise refusal(
                ValueError("The report differs from the sealed receipts."),
                "REPORT_MISMATCH",
                variant="report_only",
                message="The report differs from the sealed receipts.",
            )
    else:
        write_text(path, text)
    return f"{'Checked' if check else 'Wrote'} {path}"
