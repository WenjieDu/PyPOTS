"""
Shared utilities for PyPOTS CLI commands.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import io
import os
import subprocess
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

import click


@contextmanager
def training_log(directory, *, filename="training.log", console=None):
    """Keep training diagnostics in one UTF-8 file for the life of the CLI operation."""
    from ..utils.logging import logger_creator

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    handler = logger_creator.stream_handler
    with path.open("a", encoding="utf-8", buffering=1, errors="backslashreplace") as stream:
        click.echo(f"Training log: {path}", file=console)
        previous = handler.setStream(stream)
        try:
            with redirect_stdout(stream), redirect_stderr(stream):
                yield
        finally:
            handler.setStream(previous)


def safe_print(*values, sep: str = " ", end: str = "\n", file=None, flush: bool = False) -> None:
    """Print human-readable CLI text without failing on limited stream encodings.

    Unicode is preserved when the target stream can encode it. Characters that
    are unsupported by the stream are escaped with ``backslashreplace`` instead
    of raising ``UnicodeEncodeError``. This is intentionally local to PyPOTS CLI
    output and does not reconfigure ``sys.stdout`` or ``sys.stderr``.
    """
    stream = sys.stdout if file is None else file
    message = sep.join(str(value) for value in values) + end
    encoding = getattr(stream, "encoding", None)
    if encoding:
        message = message.encode(encoding, errors="backslashreplace").decode(encoding)
    try:
        stream.write(message)
    except UnicodeEncodeError as exc:
        message = message.encode(exc.encoding, errors="backslashreplace").decode(exc.encoding)
        stream.write(message)
    if flush:
        stream.flush()


def _has_real_fileno(stream) -> bool:
    """Return True if *stream* backs a real OS file descriptor.

    Click's CliRunner (used in tests) replaces sys.stdout / sys.stderr with
    in-memory StringIO objects that raise ``io.UnsupportedOperation`` when
    ``.fileno()`` is called.  subprocess.Popen requires a real fd when a
    stream is passed directly, so we must detect this situation and fall back
    to subprocess.PIPE + manual forwarding instead.
    """
    try:
        stream.fileno()
        return True
    except (AttributeError, io.UnsupportedOperation):
        return False


def execute_command(command: str, verbose: bool = True):
    """Run a shell command, streaming output to stdout/stderr when verbose.

    Parameters
    ----------
    command : str
        The shell command to execute.
    verbose : bool
        If True, stream output in real time. If False, capture it.

    Returns
    -------
    exec_result :
        The completed process result.
    """
    from ..utils.logging import logger

    logger.info(f"Executing '{command}'...")
    if verbose:
        # When sys.stdout / sys.stderr are real file objects (normal CLI usage)
        # pass them directly to Popen so output is streamed in real time.
        # When they are in-memory wrappers (e.g. Click's CliRunner in tests)
        # they have no underlying fd, so we capture via PIPE and forward
        # manually – this also lets the test runner capture the output.
        stdout_dest = sys.stdout if _has_real_fileno(sys.stdout) else subprocess.PIPE
        stderr_dest = sys.stderr if _has_real_fileno(sys.stderr) else subprocess.PIPE

        exec_result = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            close_fds=True,
            stdout=stdout_dest,
            stderr=stderr_dest,
            universal_newlines=True,
            shell=True,
            bufsize=1,
        )
        stdout_output, stderr_output = exec_result.communicate()

        # Forward captured output to sys.stdout/sys.stderr (no-op when the
        # streams were passed directly, because communicate() returns None).
        if stdout_output:
            sys.stdout.write(stdout_output)
        if stderr_output:
            sys.stderr.write(stderr_output)
    else:
        exec_result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            shell=True,
            check=False,
        )

    if exec_result.returncode != 0:
        raise RuntimeError(exec_result.stdout, exec_result.stderr)
    return exec_result


def check_if_under_root_dir(strict: bool = True):
    """Check if under the root dir of PyPOTS project.

    Parameters
    ----------
    strict : bool, default = True,
        Whether to raise a RuntimeError if currently not under the root dir of PyPOTS project.

    Returns
    -------
    check_result : bool,
        Whether currently under the root dir of PyPOTS project.
    """
    all_files_under_current_dir = set(os.listdir("."))
    check_result = all_files_under_current_dir.issuperset(
        {
            ".github",
            "docs",
            "pypots",
            "pyproject.toml",
        }
    )

    if strict and not check_result:
        raise RuntimeError(
            f"Current directory {os.getcwd()} is missing PyPOTS checkout files. "
            "Change to the PyPOTS root containing pyproject.toml, pypots/, docs/ and .github/, then retry."
        )

    return check_result
