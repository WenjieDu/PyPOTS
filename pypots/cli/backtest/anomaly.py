"""Anomaly detection commands for backtesting."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pathlib import Path

import click

from pypots.utils.refusals import refusal

from ..agent_contract import verification_failure
from ..workflows.configuration import load_config
from .imputation import JSON_OPTION, RUN_OPTION, imputation_command
from .options import EXPLORATORY, EXPLORATORY_REASON, RETRY, SELECT_OUTPUT, test_mode


@click.group(help="Compare threshold-free anomaly scores on an AI4TS anomaly protocol")
def anomaly():
    """Select, test and verify anomaly detectors."""


@anomaly.command()
@click.option("--input", "source", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plan", "plan_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@SELECT_OUTPUT
@click.option("--candidates", default="DLinear", help="Comma-separated PyPOTS detectors.")
@click.option("--configs", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--max_epochs", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--budget_seconds", type=click.FloatRange(min=0, min_open=True), default=1800)
@click.option("--window", type=click.IntRange(min=2), default=32)
@click.option(
    "--detector-per-entity",
    is_flag=True,
    help="Train one detector per entity. Default: one for all entities that have the same number of features.",
)
@click.option("--device", default="cpu")
@click.option("--seed", type=click.IntRange(0, 2**32 - 1), default=2024)
@click.option("--threshold_quantile", "quantile", type=click.FloatRange(0, 1))
@click.option("--anomaly_rate", type=click.FloatRange(0, 1, min_open=True))
@click.option("--bootstrap", type=click.IntRange(min=1), help="Paired bootstrap replicate count.")
@click.option(
    "--block",
    help="Point-label bootstrap block duration or observation count. Default: the larger of the longest labelled "
    "event before test and the cube root of the test span",
)
@click.option(
    "--independent-entities", is_flag=True, help="Declare independent point-labelled entities without a common clock."
)
@click.option("--resume", is_flag=True)
@JSON_OPTION
@click.pass_context
@imputation_command
def select(ctx, source, plan_path, candidates, configs, seed, quantile, anomaly_rate, **options):
    from ai4ts.evaluation.anomaly import build_plan
    from ai4ts.evaluation.receipts import read_json

    from ...anomaly_detection.backtest.run import select as select_run

    if plan_path and (
        quantile is not None or anomaly_rate is not None or ctx.get_parameter_source("seed").name == "COMMANDLINE"
    ):
        raise ValueError("Set seed and scoring rules in the plan or CLI options.")
    plan = (
        read_json(plan_path)
        if plan_path
        else build_plan(source, seed=seed, quantile=quantile, anomaly_rate=anomaly_rate)
    )
    return select_run(
        source,
        plan=plan,
        candidates=tuple(name.strip() for name in candidates.split(",")),
        configs=load_config(configs) if configs else None,
        command=ctx.meta["backtest_command"],
        **options,
    )


@anomaly.command()
@RUN_OPTION
@RETRY
@EXPLORATORY
@EXPLORATORY_REASON
@JSON_OPTION
@click.pass_context
@imputation_command
def test(ctx, output, retry, exploratory, reason):
    from ...anomaly_detection.backtest.run import test_run

    return test_run(
        output, mode=test_mode(retry, exploratory, reason), reason=reason, command=ctx.meta["backtest_command"]
    )


@anomaly.command()
@RUN_OPTION
@JSON_OPTION
@imputation_command
@verification_failure
def verify(output):
    from ai4ts.evaluation.anomaly import verify_run

    from ...forecasting.backtest.artifacts import run_lock

    with run_lock(output):
        return verify_run(output)


@anomaly.command()
@RUN_OPTION
@click.option("--section", type=click.Choice(["summary", "validation", "test"]), default="summary")
@JSON_OPTION
@imputation_command
def show(output, section):
    from ai4ts.evaluation.receipts import read_receipts

    selection, tested, _ = read_receipts(output, selection=True, test=section != "validation")
    if section == "summary":
        return {
            "status": (tested or selection)["status"],
            "selected_method": selection["selected_method"],
            "mode": selection["plan"]["mode"],
        }
    return selection if section == "validation" else tested or {"status": "not_tested"}


@anomaly.command()
@RUN_OPTION
@click.option("--output", "path", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--check", is_flag=True)
@imputation_command
def report(output, path, check):
    from ai4ts.evaluation.receipts import write_text

    from ...anomaly_detection.backtest.views import render_report

    content = render_report(output)
    if path is None:
        if check:
            raise click.UsageError("Provide --output when checking an existing report.")
        return content
    if path.resolve().is_relative_to(output.resolve()):
        raise ValueError("Write the report outside the sealed run directory.")
    if check:
        from .payloads import report_check

        report_check()
        if path.read_bytes() != content.encode():
            raise refusal(
                ValueError("The report differs from the sealed receipts."),
                "REPORT_MISMATCH",
                variant="report_only",
                message="The report differs from the sealed receipts.",
            )
    else:
        write_text(path, content)
    return {"status": "checked" if check else "written", "path": str(path)}
