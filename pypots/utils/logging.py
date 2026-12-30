"""
Configure logging here.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from warnings import catch_warnings, simplefilter

from tsdb.utils.logging import Logger

# initialize a logger for PyPOTS logging
logger_creator = Logger(name="PyPOTS running log")
logger = logger_creator.logger

# set while a model built with verbose=False is running; scoped to that call, never global
_quiet = ContextVar("pypots_quiet_logging", default=False)
_silent = ContextVar("pypots_silent_logging", default=False)


class _QuietFilter(logging.Filter):
    """Drop records below WARNING while a quiet model is running, and below ERROR in a silent context."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _silent.get():
            return record.levelno >= logging.ERROR
        return record.levelno >= logging.WARNING or not _quiet.get()


if not any(isinstance(f, _QuietFilter) for f in logger.filters):
    logger.addFilter(_QuietFilter())


@contextmanager
def quiet_logging(enabled: bool = True):
    """Suppress PyPOTS INFO and DEBUG records within this context only (innermost context wins)."""
    token = _quiet.set(enabled)
    try:
        yield
    finally:
        _quiet.reset(token)


@contextmanager
def silent_logging():
    """Suppress the messages of models that are built only to check or time them. Errors still show."""
    token = _silent.set(True)
    try:
        with catch_warnings():
            simplefilter("ignore", UserWarning)
            yield
    finally:
        _silent.reset(token)
