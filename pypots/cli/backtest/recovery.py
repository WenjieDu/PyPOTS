"""Bind read-only backtest recovery to the current CLI invocation."""

# License: BSD-3-Clause

import shlex

import click

from ...utils import tsa_cli_core as core
from ..agent_contract import TOOL


def run_args(run):
    """Keep the parsed run directory in one Click option value, even if it starts with a dash."""
    value = str(run)
    return [f"--run={value}"] if value.startswith("-") else ["--run", value]


STARTED = "A test was started and has no closed result, so if no test is running, use {command} to settle it."


def verify_args(run, task):
    group = [] if task in ("forecast", "backtest") else [task]
    return [TOOL, "backtest", *group, "verify", *run_args(run)]


def show_notice(attempts=None):
    from ...forecasting.backtest.attempts import test_state

    ctx = click.get_current_context()
    if ctx.command.name != "show":
        return None
    run = ctx.params["output"]
    task = ctx.parent.command.name
    if attempts is None:
        attempts = test_state(run)["attempts"]
    if attempts and attempts[-1]["status"] == "started":
        return STARTED.format(command=shlex.join(verify_args(run, task)))


def occupied_forecast(diagnostics, task, verb):
    """Only the local lock refusal can offer an inspection, never a nested cause or a retry."""
    primary = core.primary_error(diagnostics)
    if (
        task == "forecast"
        and verb in ("select", "test", "verify")
        and primary is not None
        and primary.get("origin") == TOOL
        and primary.get("reason") == "WORKFLOW_OCCUPIED"
        and primary.get("details") == {"workflow": "backtest"}
        and primary.get("requires_approval") is False
    ):
        return primary
    return None


def status_fix(diagnostic, run, stage):
    """The bound forecast lifecycle, not the refused invocation alone, establishes a status target."""
    if stage in ("selecting", "selected", "tested"):
        # run is the parsed --output_dir (select) or --run (test/verify), never a saved command.
        diagnostic["fix_commands"] = [
            core.step(
                [TOOL, "backtest", "status", *run_args(run), "--json"],
                requires_approval=False,
                why="Inspect current progress before waiting.",
            )
        ]
