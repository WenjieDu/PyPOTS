"""Shared Click options for sealed backtest runs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import click

RUN_OPTION = click.option(
    "--run", "output", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path)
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


def test_mode(retry, exploratory):
    if retry and exploratory:
        raise click.UsageError("Choose either --retry or --exploratory.")
    return "retry" if retry else "exploratory" if exploratory else "first"
