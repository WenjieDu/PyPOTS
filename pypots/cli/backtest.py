"""Forecasting backtest CLI."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import shlex
import sys
from contextlib import redirect_stdout
from pathlib import Path

import click

from . import _backtest_views as views
from ._anomaly_backtest import anomaly
from ._imputation_backtest import imputation
from ._sample_backtest import sample_backtest
from .base import safe_print, training_log

_RUN = click.option("--run", "output", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
_JSON = click.option("--json", "json_output", is_flag=True, help="Emit only a compact JSON object on stdout")


def _json(value):
    click.echo(json.dumps(value, allow_nan=False, separators=(",", ":")))


def _show_command(output, section):
    return shlex.join(["pypots-cli", "backtest", "show", "--run", str(output), "--section", section])


def _selection_summary(output, summary):
    if summary["status"] == "estimated":
        rows = summary["candidates"]
        return {
            **summary,
            "candidates": [
                {**row, **({"message": row["message"][:300]} if row.get("message") else {})} for row in rows[:6]
            ],
            "candidates_total": len(rows),
            "paths": {"estimate": str(output / "estimate.json")},
            "next_steps": {"retry": "Drop --estimate_only and choose an adequate --budget_seconds to select."},
        }
    rows = summary["validation"]
    winner = summary["selected_method"]
    preview = rows[:18]
    if all(row["method"] != winner for row in preview):
        preview[-1] = next(row for row in rows if row["method"] == winner)
    return {
        "status": summary["status"],
        "selected_method": winner,
        **({"baselines_only": True} if summary.get("baselines_only") else {}),
        "validation": [{k: row[k] for k in ("method", "status", "macro_mae")} for row in preview],
        "validation_total": len(rows),
        "budget": summary["budget"],
        "paths": {"selection": str(output / "selection.json")},
        "next_steps": {**views.next_steps_view(summary["next_steps"]), "command": _show_command(output, "summary")},
    }


class _BacktestGroup(click.Group):
    def parse_args(self, ctx, args):
        ctx.meta["backtest_command"] = ["backtest", *args]
        return super().parse_args(ctx, args)


@click.group(cls=_BacktestGroup, help="Compare forecasts and baselines on held-out time series")
def backtest():
    """Run the forecasting backtest protocol."""


backtest.add_command(imputation)
backtest.add_command(anomaly)
backtest.add_command(sample_backtest("classification"))
backtest.add_command(sample_backtest("clustering"))


@backtest.command(name="select", help="Select a forecasting model or baseline on validation")
@click.option("--input", "source", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--candidates", help="Comma-separated forecasting models (required unless --baselines_only)")
@click.option("--baselines_only", is_flag=True, help="Evaluate persistence and seasonal naive without models")
@click.option("--configs", type=click.Path(exists=True, file_okay=False, path_type=Path), help="YAML/JSON overrides")
@click.option("--seasonal_period", "period", help="Season length in observation steps or as a duration, such as 24h")
@click.option(
    "--targets_only",
    type=click.Choice(["auto", "on", "off", "only"]),
    default="auto",
    show_default=True,
    help="Use auto for covariate plans, on for both variants, off for full, or only for target-only history",
)
@click.option(
    "--budget_seconds",
    type=click.FloatRange(min=0, min_open=True),
    default=1800,
    show_default=True,
    help="Total wall-clock budget, split evenly across the remaining candidates and variants. A candidate stops at "
    "the end of the epoch in which its share runs out and keeps its best validation checkpoint.",
)
@click.option(
    "--max_epochs",
    type=click.IntRange(min=1),
    help="Per-candidate cap on epochs. Without --configs, candidates train up to 100 epochs and stop early after "
    "10 epochs without validation improvement (patience).",
)
@click.option("--device", default="cpu", show_default=True)
@click.option("--seed", type=click.IntRange(min=0, max=2**32 - 1), default=2024, show_default=True)
@click.option("--output_dir", "output", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--estimate_only", is_flag=True, help="Probe candidates and write estimate.json without training")
@click.option("--resume", is_flag=True, help="Reuse completed candidates from a matching run")
@click.option("--tune_trials", type=click.IntRange(min=1), help="Optuna trials per candidate and variant")
@click.option(
    "--search_space", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Optuna YAML/JSON search space"
)
@click.option("--force_reevaluate", "force", is_flag=True, help="Allow selection after recorded test access")
@_JSON
@click.pass_context
def select(ctx, tune_trials, json_output, **options):
    output = options["output"]
    console = sys.stdout
    if not json_output and not options["estimate_only"] and not options["baselines_only"]:
        options.update(
            diagnostics=training_log(output, filename=".training.log", console=console),
            on_candidate=lambda method: safe_print(f"Evaluating {method}", file=console, flush=True),
        )
    try:
        with redirect_stdout(sys.stderr):
            from ..forecasting.backtest.selection import SelectionUsageError
            from ..forecasting.backtest.selection import select as run_select

            try:
                summary = run_select(command=ctx.meta["backtest_command"], tune_trials=tune_trials or 0, **options)
            except SelectionUsageError as error:
                raise click.UsageError(str(error)) from error
    except ImportError as error:
        raise click.ClickException(f"{error}. Install the matching PyPOTS and AI4TS packages.") from error
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        _json(_selection_summary(options["output"].resolve(), summary))
    elif options["estimate_only"]:
        if summary["estimate_scope"] == "anchor_configurations":
            click.echo("Estimates cover the anchor configuration for each candidate and variant before trial sampling.")
        click.echo(f"{'Candidate':<24} {'Variant':<13} {'Est. s/epoch':>12} {'Share (s)':>10} {'Epochs':>11}  Outcome")
        for row in summary["candidates"]:
            allowed, maximum = row["epochs_allowed"], row["max_epochs"]
            epochs = f"{allowed}/{maximum}" if allowed is not None else "-"
            outcome = row["predicted_outcome"] or f"{row['status']} ({row['message']})"
            click.echo(
                f"{row['model']:<24} {row['variant']:<13} {_seconds(row['seconds_per_epoch']):>12} "
                f"{row['time_share_seconds']:>10.2f} {epochs:>11}  {outcome}"
            )
        click.echo(
            f"Estimated at max epochs {summary['estimated_seconds']:.2f} s / budget {summary['budget_seconds']:g} s"
        )
        click.echo(f"Estimate saved in {options['output'] / 'estimate.json'}")
        click.echo("Drop --estimate_only and choose an adequate --budget_seconds to select.")
    else:
        click.echo(f"{summary['status']} — {summary['selected_method']}")
        if summary.get("baselines_only"):
            click.echo(summary["next_steps"]["message"])
            click.echo(summary["next_steps"]["add_candidates"])
        for row in summary["validation"][:10]:
            value = f"  {row['macro_mae']:.6g} MAE" if row["macro_mae"] is not None else ""
            message = f"  {row['message']}" if "message" in row else ""
            click.echo(f"{row['method']}  {row['status']}{value}{message}")
        click.echo(
            f"{'Candidate':<24} {'Variant':<13} {'Est. s/epoch':>12} {'Act. s/epoch':>12} "
            f"{'Epochs':>6} {'Best':>5}  {'Stop reason':<12} Still improving"
        )
        for row in summary["costs"][:10]:
            improving = "yes" if row["still_improving"] else "no"
            click.echo(
                f"{row['model']:<24} {row['variant']:<13} {_seconds(row['seconds_per_epoch']):>12} "
                f"{_seconds(row['actual_seconds_per_epoch']):>12} {row['epochs']:>6} "
                f"{row['best_epoch'] or '-':>5}  {row['stop_reason']:<12} {improving}"
            )
        for suggestion in summary["next_steps"].get("inconclusive_candidates", ())[:1]:
            click.echo(f"{suggestion['method']}  {suggestion['message']}")
            click.echo(suggestion["command"])
        click.echo(f"Results saved in {output}")
        click.echo(_show_command(output, "summary"))


def _seconds(value):
    return "-" if value is None else f"{value:.3f}"


@backtest.command(name="test", help="Evaluate the frozen selection and baselines on test")
@_RUN
@click.option("--bootstrap", "replicates", type=click.IntRange(min=1), default=1000, show_default=True)
@click.option("--block", default="7d", show_default=True, help="Moving block duration or positive origin count")
@click.option("--force_reevaluate", "force", is_flag=True, help="Record a new test access after a prior attempt")
@_JSON
@click.pass_context
def test(ctx, output, replicates, block, force, json_output):
    try:
        with redirect_stdout(sys.stderr):
            from ..forecasting.backtest.heldout import test_run

            result = test_run(output, replicates, block, force, ctx.meta["backtest_command"])
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        _json(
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
                "next_steps": {"show_section": "test", "command": _show_command(output, "test")},
            }
        )
    else:
        click.echo(f"{result['status']} — {result['selected_method']}")
        for name, value in result["metrics"].items():
            click.echo(f"{name}: {value:.6g}")
        click.echo(_show_command(output, "test"))


@backtest.command(name="verify", help="Verify backtest hashes and recompute reported metrics")
@_RUN
@_JSON
def verify(output, json_output):
    try:
        with redirect_stdout(sys.stderr):
            from ..forecasting.backtest.verification import verify_run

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


@backtest.command(help="Read a compact section of saved backtest results")
@_RUN
@click.option("--section", type=click.Choice(views.SECTIONS), default="summary", show_default=True)
@click.option("--offset", type=click.IntRange(min=0), default=0, help="Start the next page at this row offset")
@_JSON
def show(output, section, offset, json_output):
    try:
        result = views.show_run(output, section, offset)
    except (ValueError, OSError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    if result.get("status") == "not_tested":
        result["next_steps"] = {
            "command": shlex.join(["pypots-cli", "backtest", "test", "--run", str(output)]),
        }
    if json_output:
        _json(result)
    elif section == "summary":
        budget = result["budget"]
        click.echo(f"{result['status']} — {result['selected_method']}")
        click.echo(f"Budget used {budget['budget_seconds_used']:.2f} / {budget['budget_seconds']:g} s")
        for key, value in result["next_steps"].items():
            if key == "inconclusive_candidates":
                for row in value:
                    click.echo(f"{row['method']}  {row['message']}\n{row['command']}")
            elif key == "untried_eligible_models":
                for row in value:
                    click.echo(f"{row['method']}  untried, estimated {row['estimated_seconds']:.3g} s")
            else:
                click.echo(f"{key}: {value}")
    elif result.get("status") == "not_tested":
        click.echo("No completed test receipt.")
        click.echo(result["next_steps"]["command"])
    else:
        click.echo(views.table(section, result["rows"]))
        if section == "validation":
            for row in result["rows"]:
                if row.get("message"):
                    click.echo(f"{row['method']}: {row['message']}")
        if "comparisons" in result:
            click.echo("\n" + views.table("comparisons", result["comparisons"]))
        if "csv" in result:
            click.echo(f"All {result['total']} rows: {result['csv']}")
        if result.get("next_offset") is not None:
            click.echo(f"Next page: --offset {result['next_offset']} ({result['total']} rows total)")


@backtest.command(help="Write or check a Markdown report from saved backtest results")
@_RUN
@click.option(
    "--output",
    "path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Markdown file outside --run",
)
@click.option("--check", is_flag=True, help="Fail if the file differs from the current artifact-backed report")
def report(output, path, check):
    run, path = output.resolve(), path.resolve()
    try:
        if path.is_relative_to(run):
            raise ValueError("Set --output to a Markdown path outside --run to preserve the seal.")
        contents = views.render_report(run)
        if check:
            if not path.is_file() or path.read_bytes() != contents.encode("utf-8"):
                command = shlex.join(["pypots-cli", "backtest", "report", "--run", str(output), "--output", str(path)])
                raise ValueError(
                    f"Report differs from the run artifacts or is missing: {path}. Regenerate with {command}"
                )
        else:
            with click.open_file(path, mode="wb", atomic=True) as stream:
                stream.write(contents.encode("utf-8"))
    except (ValueError, OSError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{'Checked' if check else 'Wrote'} {path}")


@backtest.command(help="Show selection progress without reading training logs")
@_RUN
@_JSON
def status(output, json_output):
    try:
        result = views.run_status(output)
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
