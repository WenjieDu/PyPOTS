"""Producer-owned PyPOTS refusals, preserving exception types and persisted strings."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

from . import tsa_cli_core as core


def resume_variant(bound_plan, saved):
    """A retry without approval requires an intact recorded plan; unknown is conservative."""
    from ai4ts.data_protocols.preparation.registry import file_sha256

    try:
        run = bound_plan.parent
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        hashes = manifest["artifacts"]
        intact = (
            file_sha256(bound_plan) == saved["identity"]["plan_sha256"] == hashes["plan.json"]
            and file_sha256(run / "run.json") == hashes["run.json"]
        )
    except (OSError, KeyError, TypeError, ValueError):
        intact = False
    return "invocation_mismatch" if intact else "bound_config_changed"


def invalid_config(field, message):
    """Identify the invalid field before passing the configuration to a library."""
    return refusal(
        ValueError(message), "CONFIGURATION_INVALID", variant="correct", details={"field": field, "check": "format"}
    )


def invalid_overrides(message, *, constructor=False):
    """Keep candidate configuration errors consistent at validation and execution."""
    return refusal(
        ValueError(message),
        "CONFIGURATION_INVALID",
        variant="constructor" if constructor else "overrides",
        details={"field": "candidate", "check": "constructor" if constructor else "requested"},
    )


def missing_options(error, name, missing):
    """The constructor options that a candidate needs from the user, as the caller's own exception type."""
    from .artifact_registry import _PRETRAINED

    pretrained = name in _PRETRAINED
    check = "pretrained" if pretrained else "required"
    return refusal(
        error(
            f"{name} {'loads pretrained weights and ' if pretrained else ''}has constructor options without a default: "
            f"{', '.join(missing)}."
        ),
        "CONFIGURATION_INVALID",
        variant=check,
        details={"field": "candidate", "check": check},
    )


def ineligible_model(error, name, message):
    """An existing model that a comparison cannot use, as the caller's own exception type."""
    return refusal(error(message), "CANDIDATE_UNSUPPORTED", variant="choose", details={"model": name})


def classified(error, category):
    """State a category at a producer without inventing a reason or recovery."""
    error.category = category
    return error


def refusal_details(reason, details):
    """Bound optional echoes against the installed registry without cutting values."""
    return core.bounded_refusal_details(core.load_registry(Path(__file__).with_name("reasons.json")), reason, details)


def refusal(error, reason, *, variant=None, details=None, message=None):
    """State a registered producer refusal while preserving its exception type."""
    return core.registered_error(
        error,
        core.load_registry(Path(__file__).with_name("reasons.json")),
        reason,
        variant=variant,
        details=refusal_details(reason, details),
        message=message,
    )
