"""Forecasting backtest CLI."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import click


class _BacktestGroup(click.Group):
    def parse_args(self, ctx, args):
        ctx.meta["backtest_command"] = ["backtest", *args]
        return super().parse_args(ctx, args)


@click.group(cls=_BacktestGroup, help="Compare forecasts and baselines on held-out time series")
def backtest():
    """Run the forecasting backtest protocol."""


@backtest.command(name="select", help="Select a forecasting model or baseline on validation")
@click.option("--input", "source", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--candidates", required=True, help="Comma-separated installed forecasting model names")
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
@click.option("--json", "json_output", is_flag=True, help="Emit a short JSON summary")
@click.pass_context
def select(ctx, tune_trials, json_output, **options):
    try:
        with redirect_stdout(sys.stderr) if json_output else nullcontext():
            from ..forecasting.backtest.selection import select as run_select

            summary = run_select(command=ctx.meta["backtest_command"], tune_trials=tune_trials or 0, **options)
    except ImportError as error:
        raise click.ClickException(f"{error}. Install the matching PyPOTS and AI4TS packages.") from error
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        click.echo(json.dumps(summary, allow_nan=False))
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
    else:
        click.echo(f"{summary['status']} — {summary['selected_method']}")
        for row in summary["validation"]:
            value = f"  {row['macro_mae']:.6g} MAE" if row["macro_mae"] is not None else ""
            message = f"  {row['message']}" if "message" in row else ""
            click.echo(f"{row['method']}  {row['status']}{value}{message}")
        click.echo(
            f"{'Candidate':<24} {'Variant':<13} {'Est. s/epoch':>12} {'Act. s/epoch':>12} "
            f"{'Epochs':>6} {'Best':>5}  {'Stop reason':<12} Still improving"
        )
        for row in summary["costs"]:
            improving = "yes" if row["still_improving"] else "no"
            click.echo(
                f"{row['model']:<24} {row['variant']:<13} {_seconds(row['seconds_per_epoch']):>12} "
                f"{_seconds(row['actual_seconds_per_epoch']):>12} {row['epochs']:>6} "
                f"{row['best_epoch'] or '-':>5}  {row['stop_reason']:<12} {improving}"
            )
        for suggestion in summary["next_steps"].get("inconclusive_candidates", ()):
            click.echo(f"{suggestion['method']}  {suggestion['message']}")
            click.echo(suggestion["command"])
        click.echo(f"Results saved in {options['output']}")


def _seconds(value):
    return "-" if value is None else f"{value:.3f}"


@backtest.command(name="test", help="Evaluate the frozen selection and baselines on test")
@click.option("--run", "output", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--bootstrap", "replicates", type=click.IntRange(min=1), default=1000, show_default=True)
@click.option("--block", default="7d", show_default=True, help="Moving block duration or positive origin count")
@click.option("--force_reevaluate", "force", is_flag=True, help="Record a new test access after a prior attempt")
@click.option("--json", "json_output", is_flag=True, help="Emit a short JSON summary")
@click.pass_context
def test(ctx, output, replicates, block, force, json_output):
    try:
        with redirect_stdout(sys.stderr) if json_output else nullcontext():
            from ..forecasting.backtest.heldout import test_run

            result = test_run(output, replicates, block, force, ctx.meta["backtest_command"])
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(result, allow_nan=False, indent=None if json_output else 2))


@backtest.command(name="verify", help="Verify backtest hashes and recompute reported metrics")
@click.option("--run", "output", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--json", "json_output", is_flag=True, help="Emit a JSON summary")
def verify(output, json_output):
    from ..forecasting.backtest.verification import verify_run

    try:
        result = verify_run(output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(
        json.dumps(result, allow_nan=False)
        if json_output
        else f"Verified {result['artifacts']} artifacts and forecast metrics."
    )
