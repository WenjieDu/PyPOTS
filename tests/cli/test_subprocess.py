"""Check command failures retain only readable diagnostics."""

# License: BSD-3-Clause

import os
import shlex
import subprocess
import sys

import pytest

from pypots.cli.base import execute_command


@pytest.mark.parametrize("verbose", (True, False))
def test_failed_command_reports_bounded_decoded_tails(verbose, capfd):
    child = (
        "import sys\n"
        "sys.stdout.write('old ' + 'stdout\\n' + 'a' * 80000 + '\\nstdout café\\n')\n"
        "sys.stderr.write('old ' + 'stderr\\n' + 'b' * 80000 + '\\nstderr café\\n')\n"
        "sys.exit(7)"
    )

    if os.name == "nt":
        child = child.replace("\n", "; ")
    with pytest.raises(RuntimeError) as error:
        execute_command(
            (subprocess.list2cmdline if os.name == "nt" else shlex.join)([sys.executable, "-c", child]), verbose=verbose
        )
    message = str(error.value)
    assert "exit code 7" in message
    assert "stdout café" in message
    assert "stderr café" in message
    assert "old stdout" not in message
    assert "old stderr" not in message
    assert len(message) < 10_000

    captured = capfd.readouterr()
    assert ("old stdout" in captured.out) is verbose
    assert ("old stderr" in captured.err) is verbose
