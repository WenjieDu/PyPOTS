"""
Test cases for the reconstruction-based anomaly scores of the anomaly detection models.
"""

# License: BSD-3-Clause

import numpy as np
import pytest
import torch

from pypots.anomaly_detection import TEFN, DLinear
from pypots.anomaly_detection.base import _calc_anomaly_score


class _LevelReconstructor(torch.nn.Module):
    """Reconstructs every value, observed or missing, at the constant series level."""

    def __init__(self, level: float) -> None:
        super().__init__()
        self.level = level

    def forward(self, inputs: dict, **kwargs) -> dict:
        return {"reconstruction": torch.full_like(inputs["X"], self.level)}


def test_anomaly_score_ignores_missing_values() -> None:
    X = torch.tensor([[[1.0, 0.0, 3.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]])
    missing_mask = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]])
    reconstruction = torch.tensor([[[2.0, 5.0, 1.0], [7.0, 7.0, 7.0], [2.0, 2.0, 5.0]]])

    score = _calc_anomaly_score(X, reconstruction, missing_mask)

    # MSE over the observed features only; a step without observed features scores 0
    torch.testing.assert_close(score, torch.tensor([[(1.0 + 4.0) / 2, 0.0, 9.0 / 3]]))


@pytest.mark.parametrize("model_class", [DLinear, TEFN])
def test_predict_does_not_flag_missing_values_as_anomalies(model_class) -> None:
    rng = np.random.default_rng(0)
    n_samples, n_steps, n_features, level = 20, 8, 4, 5.0

    def make_set(n_anomalies: int) -> tuple[np.ndarray, np.ndarray]:
        X = level + 0.1 * rng.standard_normal((n_samples, n_steps, n_features))
        y = np.zeros(n_samples * n_steps, dtype=int)
        y[rng.choice(n_samples * n_steps, n_anomalies, replace=False)] = 1
        X.reshape(-1, n_features)[y == 1] += 3.0
        missing = rng.random((n_samples * n_steps, n_features)) < 0.2
        missing[y == 1] = False
        X.reshape(-1, n_features)[missing] = np.nan
        return X, y

    X_train, _ = make_set(0)
    X_test, y_test = make_set(8)

    if model_class is DLinear:
        detector = DLinear(n_steps, n_features, anomaly_rate=0.05, moving_avg_window_size=3, epochs=1)
    else:
        detector = TEFN(n_steps, n_features, anomaly_rate=0.05, n_fod=2, epochs=1)
    detector.model = _LevelReconstructor(level)
    detector.train_set = {"X": X_train}

    anomaly_pred = detector.predict({"X": X_test})["anomaly_detection"]

    # the reconstruction is exact up to noise on every normal step, so all injected anomalies must be found,
    # instead of the steps whose missing values (filled with 0) are compared against the reconstruction
    assert anomaly_pred[y_test == 1].all()
