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
@click.option("--targets_only", type=click.Choice(["auto", "on", "off"]), default="auto", show_default=True)
@click.option("--budget_seconds", type=click.FloatRange(min=0, min_open=True), default=1800, show_default=True)
@click.option("--max_epochs", type=click.IntRange(min=1), help="Per-candidate cap on configured epochs")
@click.option("--device", default="cpu", show_default=True)
@click.option("--seed", type=click.IntRange(min=0, max=2**32 - 1), default=2024, show_default=True)
@click.option("--output_dir", "output", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--resume", is_flag=True, help="Reuse completed candidates from a matching run")
@click.option("--tune_trials", type=int, help="Reserved for future tuning support")
@click.option("--json", "json_output", is_flag=True, help="Emit a short JSON summary")
@click.pass_context
def select(ctx, tune_trials, json_output, **options):
    if tune_trials is not None:
        raise click.UsageError("--tune_trials is not implemented yet. Remove it to run selection.")
    try:
        with redirect_stdout(sys.stderr) if json_output else nullcontext():
            from ..forecasting.backtest.selection import select as run_select

            summary = run_select(command=ctx.meta["backtest_command"], **options)
    except ImportError as error:
        raise click.ClickException(f"{error}. Install the matching PyPOTS and AI4TS packages.") from error
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        click.echo(json.dumps(summary, allow_nan=False))
    else:
        click.echo(f"{summary['status']} — {summary['selected_method']}")
        for row in summary["validation"]:
            value = f"  {row['macro_mae']:.6g} MAE" if row["macro_mae"] is not None else ""
            message = f"  {row['message']}" if "message" in row else ""
            click.echo(f"{row['method']}  {row['status']}{value}{message}")
        click.echo(f"Results saved in {options['output']}")
