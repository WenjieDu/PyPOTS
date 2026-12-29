"""The top-level help must tell a new user or agent what PyPOTS does and where to start."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from click.testing import CliRunner

from pypots.cli.pypots_cli import cli


def test_top_level_help_explains_pypots_and_starting_commands():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
    for text in ("partially observed time series", "missing values", "model describe --task", "compose validate"):
        assert text in result.output
    commands = result.output.split("Commands:", 1)[1].split("Choose a model", 1)[0]
    assert "..." not in commands, "command summaries must not be truncated"
    assert "list, describe, inspect, config" in commands
