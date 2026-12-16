"""CLI command for backtest select."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import sys
from contextlib import redirect_stdout
from pathlib import Path

import click

from ..agent_contract import machine_requested
from ..base import safe_print, training_log
from ..workflows.backtest_presentation import echo_json, selection_summary, show_command
from .options import JSON_OPTION, SELECT_OUTPUT


@click.command(name="select", help="Select a forecasting model or baseline on validation")
@click.option("--input", "source", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--candidates", help="Comma-separated forecasting models (required unless --baselines_only)")
@click.option("--baselines_only", is_flag=True, help="Evaluate persistence and seasonal naive without models")
@click.option("--configs", type=click.Path(exists=True, file_okay=False, path_type=Path), help="YAML/JSON overrides")
@click.option("--seasonal_period", "period", help="Season length in observation steps or as a duration, such as 24h")
@click.option(
    "--targets_only",
    type=click.Choice(["auto", "on", "off", "only", "scheduled"]),
    default="auto",
    show_default=True,
    help="Use auto for covariate plans, on for both variants, off for full, only for target-only history, "
    "or scheduled for known leads (ModernTCN needs apply_nonstationary_norm=true).",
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
@SELECT_OUTPUT
@click.option("--estimate_only", is_flag=True, help="Probe candidates and write estimate.json without training")
@click.option("--resume", is_flag=True, help="Reuse completed candidates from a matching run")
@click.option("--tune_trials", type=click.IntRange(min=1), help="Optuna trials per candidate and variant")
@click.option(
    "--search_space", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Optuna YAML/JSON search space"
)
@JSON_OPTION
@click.pass_context
def select(ctx, tune_trials, json_output, **options):
    json_output = json_output or machine_requested()
    output = options["output"]
    console = sys.stdout
    if not json_output and not options["estimate_only"] and not options["baselines_only"]:
        options.update(
            diagnostics=training_log(output, filename=".training.log", console=console),
            on_candidate=lambda method: safe_print(f"Evaluating {method}", file=console, flush=True),
        )
    try:
        with redirect_stdout(sys.stderr):
            from ...forecasting.backtest.selection import SelectionUsageError
            from ...forecasting.backtest.selection import select as run_select

            try:
                summary = run_select(command=ctx.meta["backtest_command"], tune_trials=tune_trials or 0, **options)
            except SelectionUsageError as error:
                raise click.UsageError(str(error)) from error
    except ImportError as error:
        raise click.ClickException(f"{error}. Install the matching PyPOTS and AI4TS packages.") from error
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    if json_output:
        echo_json(selection_summary(options["output"].resolve(), summary))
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
        click.echo(show_command(output, "summary"))


def _seconds(value):
    return "-" if value is None else f"{value:.3f}"
