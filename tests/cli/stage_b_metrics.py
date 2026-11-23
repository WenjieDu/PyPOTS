import numpy as np
import pytest
from sklearn import metrics

from pypots.cli.evaluate import _evaluate_clustering, _evaluate_anomaly


def test_cluster_external_truth_internal_predicted_geometry_and_degeneracy():
    truth = np.array([0, 0, 1, 1, 2, 2])
    clusters = np.array([1, 1, 2, 2, 0, 0])
    geometry = np.array([[0, 0], [0, 0.1], [3, 3], [3, 3.1], [6, 6], [6, 6.1]])
    requested = ["adjusted_rand_index", "nmi", "silhouette", "chs", "dbs"]
    result = _evaluate_clustering({"clustering": clusters, "z": geometry}, {"y": truth}, requested)
    assert result["adjusted_rand_index"] == 1 and result["nmi"] == 1 and result["scored_samples"] == 6
    assert result["silhouette"] == metrics.silhouette_score(geometry, clusters)
    collapse = _evaluate_clustering({"clustering": np.zeros(6), "z": geometry}, {"y": truth}, requested)
    assert collapse["adjusted_rand_index"] == 0 and collapse["silhouette"] is None and collapse["undefined_metrics"]
    unlabelled = _evaluate_clustering({"clustering": clusters, "z": geometry}, {}, requested)
    assert unlabelled["external_status"] == "not_evaluated" and unlabelled["nmi"] is None
    assert unlabelled["silhouette"] == result["silhouette"]
    with pytest.raises(ValueError, match="2D"):
        _evaluate_clustering({"clustering": clusters, "X": np.ones((6, 8, 3))}, {"y": truth}, requested)


def test_anomaly_true_points_masks_continuous_auc_and_fixed_decisions():
    x = np.array([[[1.0], [1.0], [np.nan], [1.0], [1.0], [0.0]]])
    valid = np.array([[[1], [1], [1], [1], [1], [0]]], dtype=bool)
    scores = np.array([[0.1, 1.0, np.nan, 0.9, 0.2, np.nan]])
    eligible = np.array([[1, 1, 0, 1, 1, 0]], dtype=bool)
    pred = {
        "anomaly_score": scores,
        "anomaly_valid_mask": eligible,
        "anomaly_detection": np.array([[0, 1, -1, 1, 0, -1]]),
        "threshold": 0.5,
    }
    truth = {"X": x, "valid_mask": valid, "anomaly_y": np.array([[0, 1, 1, 0, 1, np.nan]])}
    result = _evaluate_anomaly(pred, truth, ["precision", "recall", "f1", "roc_auc", "pr_auc"])
    assert result["scored_positions"] == 4 and result["confusion_counts"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert result["f1"] == 0.5 and result["roc_auc"] == metrics.roc_auc_score([0, 1, 0, 1], [0.1, 1.0, 0.9, 0.2])
    assert _evaluate_anomaly(pred, {"X": x, "valid_mask": valid}, ["f1"])["status"] == "not_evaluated"
    with pytest.raises(ValueError, match="threshold"):
        _evaluate_anomaly(dict(pred, threshold=2), truth, ["f1"])
    legacy = _evaluate_anomaly({"anomaly_detection": pred["anomaly_detection"].ravel()}, truth, ["roc_auc"])
    assert legacy["roc_auc"] is None and legacy["undefined_metrics"]
