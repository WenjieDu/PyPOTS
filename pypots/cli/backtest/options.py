"""Shared Click options for sealed backtest runs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import click

from pypots.utils.refusals import refusal


def check_run_task(ctx, param, output):
    if output is None or ctx.resilient_parsing:
        return output
    commands = {
        "forecasting": "backtest",
        "imputation": "imputation",
        "anomaly_detection": "anomaly",
        "classification": "classification",
        "clustering": "clustering",
    }
    expected = next(task for task, name in commands.items() if name == ctx.parent.command.name)
    for record in ("run.json", "manifest.json"):
        path = output / record
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        actual = data.get("task") if isinstance(data, dict) else None
        if isinstance(actual, str) and actual in commands and actual != expected:
            group = "" if actual == "forecasting" else " " + commands[actual]
            verb = "show" if ctx.command.name == "status" else ctx.command.name
            raise refusal(
                click.ClickException(
                    f"This run is for {actual}. This command expects {expected}. Use pypots-cli backtest{group} {verb}."
                ),
                "BACKTEST_RECORD_INVALID",
                variant="task",
                details={"record": record, "check": "binding"},
            )
    return output


RUN_OPTION = click.option(
    "--run",
    "output",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    callback=check_run_task,
)
JSON_OPTION = click.option("--json", "json_output", is_flag=True, help="Emit only a compact JSON object on stdout")


def _standalone_output(ctx, param, output):
    for ancestor in output.resolve().parents:
        manifest = ancestor / "manifest.json"
        if not manifest.is_file():
            continue
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and {"selection_status", "test_access"} <= record.keys():
            raise click.BadParameter(
                f"{output} is inside an existing backtest run at {ancestor}. "
                "Use a sibling --output_dir so this selection cannot change another run's artifacts.",
                ctx=ctx,
                param=param,
            )
    return output


SELECT_OUTPUT = click.option(
    "--output_dir",
    "output",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    callback=_standalone_output,
)


RETRY = click.option("--retry", is_flag=True, help="Retry an attempt that failed before metrics.")
EXPLORATORY = click.option("--exploratory", is_flag=True, help="Score separately after a test use.")
EXPLORATORY_REASON = click.option("--reason", help="Reason for the exploratory scoring attempt.")


def test_mode(retry, exploratory, reason=None):
    from ai4ts.evaluation.receipts import attempt_option_problem

    if retry and exploratory:
        raise refusal(
            click.UsageError("Choose either --retry or --exploratory."),
            "TEST_ATTEMPT_OPTIONS_INVALID",
            variant="recover",
            details={"options": ["--retry", "--exploratory"], "options_total": 2},
        )
    mode = "retry" if retry else "exploratory" if exploratory else "first"
    if attempt_option_problem(mode, reason):
        raise refusal(
            click.UsageError("Use a first attempt, --retry, or --exploratory with --reason."),
            "TEST_ATTEMPT_OPTIONS_INVALID",
            variant="recover",
            details={"options": ["--retry", "--reason"] if retry else ["--reason"], "options_total": 2 if retry else 1},
        )
    return mode


DEVICE = click.option(
    "--device", help="Where to train, such as cpu or cuda:0. Default: an accelerator when there is one, else the CPU."
)
MAX_EPOCHS = click.option(
    "--max_epochs",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help="Per-candidate cap on epochs. Training stops earlier after 10 epochs without improvement (patience).",
)
