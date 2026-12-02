"""CLI command for backtest report."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import shlex
from pathlib import Path

import click

from ..workflows.backtest_presentation import render_report
from .options import RUN_OPTION


@click.command(help="Write or check a Markdown report from saved backtest results")
@RUN_OPTION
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
        contents = render_report(run)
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
