"""Tests for linear probes of fixed representations."""

# License: BSD-3-Clause

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score

from pypots.utils.probe import fit_linear_probe


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(17)
    y = np.tile(["left", "right"], 18)
    x = rng.normal(scale=0.2, size=(len(y), 3))
    x[:, 0] += np.where(y == "left", -2, 2)
    x[::4, 1] = np.nan
    return x, y


def test_default_grid_and_test_scoring(binary_data):
    x, y = binary_data
    with pytest.warns(UserWarning, match="boundary.*extending"):
        pipeline, receipt = fit_linear_probe(x[:20], y[:20], x[20:28], y[20:28], X_test=x[28:], y_test=y[28:])

    assert receipt.metric == "roc_auc"
    assert np.allclose(receipt.c_grid, np.logspace(-6, 3, 15))
    assert len(receipt.validation_scores) == 15
    assert receipt.selected_c == pytest.approx(1e-6)
    assert receipt.boundary_warning
    assert receipt.test_score == 1
    assert pipeline.named_steps["simpleimputer"].strategy == "median"
    assert pipeline.named_steps["simpleimputer"].statistics_ == pytest.approx(np.nanmedian(x[:20], axis=0))
    imputed_train = pipeline.named_steps["simpleimputer"].transform(x[:20])
    assert pipeline.named_steps["standardscaler"].mean_ == pytest.approx(imputed_train.mean(axis=0))


def test_cv_scores_use_fold_fitted_preprocessing(binary_data, recwarn):
    x, y = binary_data
    x[:, 0] -= np.where(y == "left", -1.9, 1.9)
    grid = [0.001, 0.1, 10]
    pipeline, receipt = fit_linear_probe(x, y, cv=3, C_grid=grid, class_weight="balanced")
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    expected = [
        cross_val_score(
            clone(pipeline).set_params(logisticregression__C=c), x, y, cv=splitter, scoring="roc_auc"
        ).mean()
        for c in grid
    ]

    assert receipt.validation_scores == pytest.approx(expected)
    assert receipt.selected_c == grid[np.argmax(expected)]
    assert receipt.boundary_warning == any("grid boundary" in str(w.message) for w in recwarn)
    assert pipeline.named_steps["logisticregression"].class_weight == "balanced"
    assert receipt.test_score is None


@pytest.mark.parametrize(("metric", "scorer"), [(None, "balanced_accuracy"), ("roc_auc", "roc_auc_ovr")])
def test_multiclass(metric, scorer):
    rng = np.random.default_rng(11)
    y = np.tile(["a", "b", "c"], 10)
    x = np.tile(np.eye(3), (10, 1)) + rng.normal(scale=0.05, size=(len(y), 3))
    with pytest.warns(UserWarning, match="boundary"):
        pipeline, receipt = fit_linear_probe(x[:21], y[:21], x[21:], y[21:], C_grid=[0.1, 1, 10], metric=metric)

    assert receipt.metric == scorer
    assert receipt.validation_scores == pytest.approx([1, 1, 1])
    assert pipeline.predict(x[21:]).tolist() == y[21:].tolist()
