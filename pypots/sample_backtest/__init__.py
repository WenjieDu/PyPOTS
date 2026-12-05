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
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name], __name__), name)
