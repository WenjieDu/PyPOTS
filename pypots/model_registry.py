"""Resolve PyPOTS model classes by task and name.

This is the public entry point for model lookup. The definitions live in
``pypots.utils._model_registry``, which the HPO API and the CLI share.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from .utils._model_registry import SUPPORTED_TASKS, TASK_MODULES, get_model_class, list_available_models

__all__ = ["SUPPORTED_TASKS", "TASK_MODULES", "get_logger", "get_model_class", "list_available_models"]


def get_logger():
    """Lazy-load the PyPOTS logger to avoid triggering heavy imports at module level."""
    from .utils.logging import logger

    return logger
