"""Linear classification probes for fixed feature matrices."""

# License: BSD-3-Clause
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pypots.utils.refusals import refusal


@dataclass
class LinearProbeReceipt:
    """Selection scores in grid order and optional holdout/test scores."""

    c_grid: list[float]
    validation_scores: list[float]
    selected_c: float
    boundary_warning: bool
    metric: str
    holdout_score: float | None
    test_score: float | None


def fit_linear_probe(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: ArrayLike | None = None,
    y_val: ArrayLike | None = None,
    *,
    X_test: ArrayLike | None = None,
    y_test: ArrayLike | None = None,
    cv: int | None = None,
    C_grid: ArrayLike | None = None,
    metric: str | None = None,
    class_weight: dict | str | None = None,
):
    """Fit a linear classification probe and select its L2 regularization.

    Parameters
    ----------
    X_train, y_train : array-like
        The training feature matrix (samples by features) and class labels.
    X_val, y_val : array-like, optional
        Validation features and labels. Required when ``cv`` is None. With CV,
        these inputs are an optional holdout scored after selection.
    X_test, y_test : array-like, optional
        Test features and labels, scored once after selection.
    cv : int, optional
        Select by mean score across this many stratified folds of the training set.
    C_grid : array-like, optional
        Positive inverse regularization strengths. Defaults to 15 log-spaced
        points from 1e-6 to 1e3. Ties favor the smallest C.
    metric : {"roc_auc", "balanced_accuracy"}, optional
        Defaults to AUROC for binary labels and balanced accuracy for multiclass
        labels. Multiclass AUROC uses macro one-vs-rest averaging.
    class_weight : dict or "balanced", optional
        Class weights passed to logistic regression.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline
        Median imputation, standardization, and L2 logistic regression fitted on
        the training set. During CV, all steps are fitted within each fold.
    receipt : LinearProbeReceipt
        Grid and per-C selection scores, selected C, boundary warning flag, and
        any holdout or test score.
    """
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import get_scorer
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("Linear probes require scikit-learn. Install it with `pip install scikit-learn`.") from exc

    if (X_val is None) != (y_val is None) or (cv is None and X_val is None):
        raise refusal(
            ValueError("Provide both X_val and y_val, or set cv for selection on the training set."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "validation", "check": "selection_pair"},
        )
    if (X_test is None) != (y_test is None):
        raise refusal(
            ValueError("Provide both X_test and y_test to score the test set."),
            "EVALUATION_TRUTH_MISSING",
            variant="recover",
            details={"field": "test_pair", "task": "representation"},
        )
    grid = np.logspace(-6, 3, 15) if C_grid is None else np.asarray(C_grid, dtype=float)
    if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid > 0)):
        raise refusal(
            ValueError("C_grid must be a non-empty sequence of finite, positive values."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "C_grid", "check": "positive_grid"},
        )
    if metric is None:
        metric = "roc_auc" if np.unique(y_train).size == 2 else "balanced_accuracy"
    if metric not in {"roc_auc", "balanced_accuracy"}:
        raise refusal(
            ValueError("metric must be 'roc_auc' or 'balanced_accuracy'."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "metric", "check": "selection_metric"},
        )
    if metric == "roc_auc" and np.unique(y_train).size > 2:
        metric = "roc_auc_ovr"
    scorer = get_scorer(metric)
    splitter = None if cv is None else StratifiedKFold(n_splits=cv, shuffle=True, random_state=0)

    def make_probe(c):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=1000, class_weight=class_weight),
        )

    scores = []
    best_score, best_c, best_probe = float("-inf"), float("inf"), None
    for c in grid.tolist():
        probe = make_probe(c)
        if splitter is None:
            probe.fit(X_train, y_train)
            score = float(scorer(probe, X_val, y_val))
        else:
            score = float(
                cross_val_score(probe, X_train, y_train, cv=splitter, scoring=scorer, error_score="raise").mean()
            )
        if not np.isfinite(score):
            raise refusal(
                ValueError(f"{metric} is undefined for the selection data. Check the class labels in each split."),
                "EVALUATION_TRUTH_MISSING",
                variant="recover",
                details={"field": "selection_labels", "task": "representation"},
            )
        scores.append(score)
        if (score, -c) > (best_score, -best_c):
            best_score, best_c, best_probe = score, c, probe

    if splitter is not None:
        best_probe.fit(X_train, y_train)
    boundary = best_c in (grid.min(), grid.max())
    if boundary:
        warnings.warn(f"Selected C={best_c:g} lies on the grid boundary. Consider extending C_grid.", stacklevel=2)
    holdout_score = best_score if splitter is None else None
    if splitter is not None and X_val is not None:
        holdout_score = float(scorer(best_probe, X_val, y_val))
    test_score = float(scorer(best_probe, X_test, y_test)) if X_test is not None else None
    return best_probe, LinearProbeReceipt(grid.tolist(), scores, best_c, boundary, metric, holdout_score, test_score)
