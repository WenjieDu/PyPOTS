"""Shared classification and clustering commands for backtesting."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import sys
from contextlib import redirect_stdout
from functools import wraps
from pathlib import Path

import click

from pypots.utils.refusals import refusal

from ..agent_contract import CommandError, publish
from ..workflows.configuration import load_config
from .options import EXPLORATORY, EXPLORATORY_REASON, RETRY, SELECT_OUTPUT, test_mode

_SOURCE = click.option("--input", "source", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
_RUN = click.option("--run", "output", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
_JSON = click.option("--json", "json_output", is_flag=True)


def _command(fn):
    @wraps(fn)
    def invoke(*args, json_output=False, **kwargs):
        try:
            with redirect_stdout(sys.stderr):
                result = fn(*args, **kwargs)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as error:
            # Preserve our own typed INPUT refusal at the existing Click boundary.
            # A same-origin reason is not a child-tool invocation; retain the legacy
            # category/exit of other cases until their own migration is reviewed.
            if (
                getattr(error, "origin", None) == "pypots-cli"
                and getattr(error, "category", None) == "INPUT"
                and getattr(error, "reason", None)
            ):
                raise click.ClickException(str(error)) from error
            if fix := getattr(error, "fix", None):
                raise CommandError(str(error), fix=fix) from error
            raise click.ClickException(str(error)) from error
        if publish({"report": result} if isinstance(result, str) else result):
            return
        if isinstance(result, str):
            click.echo(result, nl=False)
        else:
            click.echo(json.dumps(result, allow_nan=False, indent=None if json_output else 2))

    return invoke


def sample_backtest(task):
    """Create sample-task verbs with an explicit protocol binding."""

    def bootstrap_options(function):
        if task == "classification":
            function = click.option(
                "--independent-samples", is_flag=True, help="Declare independence when entities are omitted."
            )(function)
            function = click.option(
                "--block",
                type=click.IntRange(min=1),
                help="Window block length in positions. Use 1 for entity or independent-sample draws.",
            )(function)
            function = click.option(
                "--bootstrap", type=click.IntRange(min=1), help="Paired bootstrap replicate count."
            )(function)
        return function

    @click.group(name=task, help=f"Compare {task} candidates on a held-out sample split.")
    def group():
        pass

    @group.command("plan")
    @_SOURCE
    @click.option("--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
    @click.option("--seed", type=click.IntRange(0, 2**32 - 1), default=2024)
    @click.option("--validation_fraction", type=click.FloatRange(0, 1, min_open=True, max_open=True), default=0.2)
    @click.option("--test_fraction", type=click.FloatRange(0, 1, min_open=True, max_open=True), default=0.2)
    @click.option("--n_clusters", type=click.IntRange(min=2))
    @click.option(
        "--embargo",
        type=click.IntRange(min=1),
        help="Positions between roles on a shared timeline. At least one window length, the default.",
    )
    @_JSON
    @_command
    def plan(source, output, **options):
        """Create an AI4TS sample split plan."""
        from ai4ts.data_protocols.preparation.source_splits import fraction_problem
        from ai4ts.evaluation.receipts import write_json
        from ai4ts.evaluation.samples import create_plan

        if field := fraction_problem(options["validation_fraction"], options["test_fraction"]):
            raise refusal(
                click.UsageError("Split fractions must be between zero and one."),
                "SPLIT_OPTIONS_INVALID",
                variant="rerun",
                details={"option": f"--{field}", "minimum": 0, "maximum": 1},
            )
        bound = create_plan(source, task, **options)
        if output.resolve() == source.resolve():
            raise ValueError("Use a different output file for the plan.")
        write_json(output, bound)
        return {"status": "planned", "path": str(output), "counts": {k: len(v) for k, v in bound["roles"].items()}}

    @group.command("select")
    @_SOURCE
    @click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
    @SELECT_OUTPUT
    @click.option("--candidates", required=True, help="Comma-separated neural models.")
    @click.option("--configs", type=click.Path(exists=True, dir_okay=False, path_type=Path))
    @click.option("--max_epochs", type=click.IntRange(min=1), default=20)
    @click.option("--budget_seconds", type=click.FloatRange(min=0, min_open=True), default=1800)
    @click.option("--device", default="cpu")
    @click.option("--seed", type=click.IntRange(0, 2**32 - 1))
    @click.option("--resume", is_flag=True)
    @bootstrap_options
    @_JSON
    @click.pass_context
    @_command
    def select(ctx, candidates, configs, **options):
        """Fit models and compare validation predictions."""
        from ...sample_backtest.run import select as select_run

        return select_run(
            **options,
            task=task,
            candidates=[name.strip() for name in candidates.split(",")],
            configs=load_config(configs) if configs else None,
            command=ctx.meta["backtest_command"],
        )

    @group.command("test")
    @_RUN
    @RETRY
    @EXPLORATORY
    @EXPLORATORY_REASON
    @_JSON
    @click.pass_context
    @_command
    def test(ctx, output, retry, exploratory, reason):
        """Evaluate the frozen candidates once on test."""
        from ...sample_backtest.run import test_run

        return test_run(
            output, task=task, mode=test_mode(retry, exploratory), reason=reason, command=ctx.meta["backtest_command"]
        )

    @group.command("verify")
    @_RUN
    @_JSON
    @_command
    def verify(output):
        """Verify run hashes and reproduce recorded scores."""
        from ai4ts.evaluation.samples import verify_run

        from ...forecasting.backtest.artifacts import run_lock

        with run_lock(output):
            return verify_run(output, task=task)

    @group.command("show")
    @_RUN
    @click.option("--section", type=click.Choice(["summary", "validation", "test"]), default="summary")
    @_JSON
    @_command
    def show(output, section):
        """Show the validation or test receipt."""
        from ai4ts.evaluation.receipts import read_json, read_receipts

        if read_json(output / "plan.json")["protocol"] != task:
            raise ValueError(f"Expected a {task} run.")
        selected, tested, _ = read_receipts(output, selection=section != "test", test=section != "validation")
        if section == "summary":
            return {
                "status": selected["status"],
                "selected_method": selected["selected_method"],
                "tested": tested is not None,
            }
        return selected or tested or {"status": "not_tested"}

    @group.command("report")
    @_RUN
    @click.option("--output", "path", type=click.Path(dir_okay=False, path_type=Path))
    @_command
    def report(output, path):
        """Render the sample backtest report."""
        from ai4ts.evaluation.receipts import read_json, write_text

        from ...sample_backtest.views import render_report

        if read_json(output / "plan.json")["protocol"] != task:
            raise ValueError(f"Expected a {task} run.")
        result = render_report(output)
        if path is not None:
            write_text(path, result)
            return f"{path}\n"
        return result

    return group
