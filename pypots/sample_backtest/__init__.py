"""Sample-level backtests with the AI4TS classification and clustering protocols."""

from importlib import import_module

# Resolve exports on demand so package imports keep optional dependencies lazy.
_EXPORTS = {
    "IneligibleSampleCandidate": ".candidates",
    "SampleCandidate": ".run",
    "SamplePrediction": ".candidates",
    "render_report": ".views",
    "commit_selection": "pypots.forecasting.backtest.selection_receipts",
    "recover_selection": "pypots.forecasting.backtest.selection_receipts",
    "select": ".run",
    "test_run": ".heldout",
    "validate_candidates": ".candidates",
    "validate_bootstrap": ".run",
}
# These can be imported, but they are not in docs/public_api.rst and may change.
_INTERNAL = {"commit_selection", "recover_selection", "validate_bootstrap"}
__all__ = [name for name in _EXPORTS if name not in _INTERNAL]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name], __name__), name)
