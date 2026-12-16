"""
Shared utilities for PyPOTS CLI commands.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import codecs
import locale
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

import click

_OUTPUT_TAIL_LENGTH = 4096


@contextmanager
def training_log(directory, *, filename="training.log", console=None):
    """Keep training diagnostics in one UTF-8 file for the life of the CLI operation."""
    from ..utils.logging import logger_creator

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    handler = logger_creator.stream_handler
    from .training_payloads import output

    with output(path, "worker_log", mode="a", encoding="utf-8", buffering=1, errors="backslashreplace") as stream:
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


def _relay_output(source, destination):
    decoder = codecs.getincrementaldecoder(locale.getpreferredencoding(False))(errors="replace")
    tail = ""
    with source:
        while True:
            chunk = source.read1(_OUTPUT_TAIL_LENGTH)
            text = decoder.decode(chunk, final=not chunk)
            if text:
                safe_print(text, end="", file=destination, flush=True)
                tail = (tail + text)[-_OUTPUT_TAIL_LENGTH:]
            if not chunk:
                return tail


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
        with (
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                close_fds=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=True,
            ) as exec_result,
            ThreadPoolExecutor(max_workers=2) as relays,
        ):
            # Drain both pipes concurrently so neither can block the child.
            stdout = relays.submit(_relay_output, exec_result.stdout, sys.stdout)
            stderr = relays.submit(_relay_output, exec_result.stderr, sys.stderr)
            stdout_output, stderr_output = stdout.result(), stderr.result()
    else:
        exec_result = subprocess.run(
            command,
            text=True,
            errors="replace",
            capture_output=True,
            shell=True,
            check=False,
        )
        stdout_output, stderr_output = exec_result.stdout, exec_result.stderr

    if exec_result.returncode != 0:
        error = RuntimeError(
            f"Command failed (exit code {exec_result.returncode}).\n"
            f"stderr tail:\n{stderr_output[-_OUTPUT_TAIL_LENGTH:]}\n"
            f"stdout tail:\n{stdout_output[-_OUTPUT_TAIL_LENGTH:]}"
        )
        error.category = "INTERNAL"
        error.diagnostic_message = (
            f"Command failed (exit code {exec_result.returncode}). Inspect the local command output."
        )
        raise error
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
        error = RuntimeError(
            f"Current directory {os.getcwd()} is missing PyPOTS checkout files. "
            "Change to the PyPOTS root containing pyproject.toml, pypots/, docs/ and .github/, then retry."
        )
        error.category = "ENVIRONMENT"
        raise error

    return check_result
