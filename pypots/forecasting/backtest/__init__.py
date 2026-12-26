"""Validation-based comparison of forecasting models and baselines."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from importlib import import_module

# Resolve exports on demand so package imports keep optional dependencies lazy.
_EXPORTS = {
    "SCORED_BASELINES": ".baselines",
    "baseline_predictions": ".baselines",
    "resolve_forecast_inputs": ".inputs",
    "forecast_variant_schedule": ".inputs",
    "validation_lead_coverage": ".data",
    "build_candidate": ".candidates",
    "training_device": ".candidates",
    "run_lock": ".artifacts",
    "commit_selection": ".selection_receipts",
    "recover_selection": ".selection_receipts",
    "select": ".selection",
    "inspect_test_state": ".attempts",
    "recover_test": ".attempts",
    "test_result": ".attempts",
    "test_state": ".attempts",
    "test_run": ".heldout",
    "plan_bootstrap": ".heldout",
    "validate_bootstrap": ".heldout",
    "validate_candidates": ".configuration",
    "verify_run": ".verification",
}
# These can be imported, but they are not in docs/public_api.rst and may change.
_INTERNAL = {
    "resolve_forecast_inputs",
    "forecast_variant_schedule",
    "validation_lead_coverage",
    "training_device",
    "commit_selection",
    "recover_selection",
    "inspect_test_state",
    "recover_test",
    "test_result",
}
__all__ = [name for name in _EXPORTS if name not in _INTERNAL]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name], __name__), name)
