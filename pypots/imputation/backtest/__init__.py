"""PyPOTS candidate fitting and run lifecycle for AI4TS imputation evaluation."""

from importlib import import_module

# Resolve exports on demand so package imports keep optional dependencies lazy.
_EXPORTS = {
    "FittedCandidate": ".run",
    "baseline_predictions": ".candidates",
    "build_model": ".candidates",
    "build_positions": ".holdout",
    "causal_baseline_predictions": ".candidates",
    "model_class": ".candidates",
    "predict_fitted_queries": ".candidate_evaluation",
    "render_report": ".views",
    "commit_selection": "pypots.forecasting.backtest.selection_receipts",
    "recover_selection": "pypots.forecasting.backtest.selection_receipts",
    "select": ".run",
    "test_run": ".run",
    "verify_run": ".verification",
    "validate_candidates": ".candidates",
    "validate_bootstrap": ".run",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name], __name__), name)
