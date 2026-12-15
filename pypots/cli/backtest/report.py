"""CLI command for backtest report."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause
import shlex
from pathlib import Path

import click

from pypots.utils.refusals import refusal

from ..agent_contract import publish, record_error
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
@click.option("--validation-only", is_flag=True, help="Render the report as it reads before held-out scoring")
def report(output, path, check, validation_only):
    run, path = output.resolve(), path.resolve()
    try:
        if path.is_relative_to(run):
            raise refusal(
                ValueError("Set --output to a Markdown path outside --run to preserve the seal."),
                "OUTPUT_PATH_UNSAFE",
                variant="fresh",
            )
        contents = render_report(run, validation_only=validation_only)
        if check:
            from .payloads import report_check

            report_check()
            if not path.is_file() or path.read_bytes() != contents.encode("utf-8"):
                args = ["pypots-cli", "backtest", "report", "--run", str(output), "--output", str(path)]
                if validation_only:
                    args.append("--validation-only")
                command = shlex.join(args)
                raise refusal(
                    ValueError(
                        f"Report differs from the run artifacts or is missing: {path}. Regenerate with {command}"
                    ),
                    "REPORT_MISMATCH",
                    variant="report_only",
                )
        else:
            with click.open_file(path, mode="wb", atomic=True) as stream:
                stream.write(contents.encode("utf-8"))
    except (ValueError, OSError, KeyError) as error:
        raise record_error(error, target="--run", fix="Inspect the saved run and its receipts.") from error
    if not publish({"status": "checked" if check else "written", "path": str(path)}):
        click.echo(f"{'Checked' if check else 'Wrote'} {path}")
