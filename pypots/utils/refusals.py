"""Producer-owned PyPOTS refusals, preserving exception types and persisted strings."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pathlib import Path

from . import tsa_cli_core as core


def refusal(error, reason, *, variant=None, details=None, message=None):
    """State a registered PyPOTS refusal at its producing condition."""
    return core.registered_error(
        error,
        core.load_registry(Path(__file__).with_name("reasons.json")),
        reason,
        variant=variant,
        details=details,
        message=message,
    )
