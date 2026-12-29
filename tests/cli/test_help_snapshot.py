"""Guard the full Click help for every registered command."""

# License: BSD-3-Clause

from pathlib import Path

import click
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli

SNAPSHOT = Path(__file__).with_name("help_snapshot.txt")


def _command_paths(command, path=()):
    yield path
    if isinstance(command, click.Group):
        with click.Context(command) as context:
            for name in command.list_commands(context):
                yield from _command_paths(command.get_command(context, name), (*path, name))


def _help_snapshot():
    runner = CliRunner()
    sections = []
    for path in _command_paths(cli):
        result = runner.invoke(cli, [*path, "--help"], prog_name="pypots-cli", terminal_width=80)
        assert result.exit_code == 0, result.output
        sections.append(result.output)
    return "\n".join(sections)


def test_cli_help_snapshot():
    assert _help_snapshot() == SNAPSHOT.read_text(encoding="utf-8")
