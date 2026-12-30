"""Known-array tests for classification meaning and future-only scoring."""

import json

import h5py
import numpy as np
import pytest
from sklearn import metrics

from pypots.classification import TS2Vec
from pypots.cli.benchmark import compute_metrics
from pypots.cli.evaluate import evaluate_classification, evaluate_forecasting, load_imputation_ground_truth
from pypots.data.saving.h5 import save_dict_into_h5


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classification_probabilities_macro_support_and_entry_points(tmp_path, n_classes):
    truth = np.arange(8) % n_classes
    probs = np.full((8, n_classes), 0.1 / (n_classes - 1))
    probs[np.arange(8), (truth + 1) % n_classes] = 0.9
    predicted = probs.argmax(axis=1)
    requested = ["accuracy", "macro_f1", "support", "confusion_matrix", "f1", "roc_auc", "pr_auc"]
    result = evaluate_classification(
        {"classification_proba": probs, "classification": predicted}, {"y": truth}, requested
    )
    assert result["accuracy"] == metrics.accuracy_score(truth, predicted)
    assert result["macro_f1"] == metrics.f1_score(
        truth, predicted, labels=range(n_classes), average="macro", zero_division=0
    )
    assert result["support"] == np.bincount(truth, minlength=n_classes).tolist()
    assert result["confusion_matrix"] == metrics.confusion_matrix(truth, predicted, labels=range(n_classes)).tolist()
    assert result["roc_auc"] == metrics.roc_auc_score(truth == 1, probs[:, 1])
    p, r, _ = metrics.precision_recall_curve(truth == 1, probs[:, 1])
    assert result["pr_auc"] == metrics.auc(r, p)
    assert result["f1"] == metrics.f1_score(truth == 1, predicted == 1, zero_division=0)
    path = tmp_path / "truth.h5"
    save_dict_into_h5({"y": truth}, str(path))
    assert compute_metrics("classification", {"classification_proba": probs}, path, requested) == result
    with pytest.raises(ValueError, match="hard classes"):
        evaluate_classification({"classification": predicted}, {"y": truth}, requested)
    with pytest.raises(ValueError, match="disagree"):
        evaluate_classification({"classification_proba": probs, "classification": truth}, {"y": truth}, requested)


def test_classification_subset_undefined_auc_and_bad_probabilities():
    gt = {"y": [2, 2], "task_state": {"classes": ["a", "b", "c"]}}
    probs = np.array([[0.1, 0.2, 0.7], [0.1, 0.2, 0.7]])
    result = evaluate_classification(
        {"classification_proba": probs}, gt, ["macro_f1", "support", "confusion_matrix", "roc_auc", "pr_auc"]
    )
    assert result["macro_f1"] == 1 / 3 and result["support"] == [0, 0, 2]
    assert result["roc_auc"] is None and result["pr_auc"] is None and result["undefined_metrics"]
    for invalid in (probs * 2, probs * np.nan, np.ones((2, 2)) / 2):
        with pytest.raises(ValueError):
            evaluate_classification({"classification_proba": invalid}, gt, ["macro_f1"])


@pytest.mark.parametrize("n_classes", [2, 3])
def test_ts2vec_svm_decision_values_are_scored_with_its_labels(tmp_path, n_classes):
    rng = np.random.default_rng(0)
    y = np.arange(48) % n_classes
    X = np.sin(np.arange(16)[None] * 0.3 * (1 + y[:, None])) + rng.normal(0, 0.3, (48, 16))
    data = {"X": X[..., None].astype(np.float32), "y": y}
    model = TS2Vec(16, 1, n_classes, n_output_dims=8, d_hidden=8, n_layers=1, epochs=1, batch_size=16, device="cpu")
    model.fit(data)
    result = model.predict(data)
    scores = result["classification_proba"]
    assert scores.min() < 0  # the default classifier returns decision values, not probabilities
    path = tmp_path / "truth.h5"
    save_dict_into_h5(data, str(path))
    metric = compute_metrics("classification", result, path, ["accuracy", "roc_auc"])
    assert metric["accuracy"] == (result["classification"] == y).mean()
    assert metric["roc_auc"] == metrics.roc_auc_score(y == 1, scores if n_classes == 2 else scores[:, 1])


def test_scores_that_are_not_probabilities_need_labels():
    truth, scores = np.array([0, 1, 1, 1, 0, 1]), np.array([0.1, 0.3, 0.8, 0.2, 0.05, 0.4])
    labels = (scores > 0.15).astype(int)  # every score lies in [0, 1], so only the labels tell the boundary
    predictions = {"classification_proba": scores, "classification": labels}
    result = evaluate_classification(predictions, {"y": truth}, ["accuracy"])
    assert result["accuracy"] == (labels == truth).mean()
    for invalid in (scores - 1, scores * np.nan):
        with pytest.raises(ValueError, match="probabilities"):
            evaluate_classification({"classification_proba": invalid}, {"y": truth}, ["accuracy"])
    for bad in ({"classification": labels[:-1]}, {"classification": labels + 0.5}):
        with pytest.raises(ValueError, match="hard classification"):
            evaluate_classification({"classification_proba": scores - 1, **bad}, {"y": truth}, ["accuracy"])


def test_legacy_binary_probability_threshold_and_target_shape():
    probabilities, truth = np.array([0.3, 0.5, 0.7, 0.2]), np.array([0, 1, 1, 0])
    result = evaluate_classification({"classification": probabilities}, {"y": truth}, ["accuracy", "f1", "roc_auc"])
    assert result["accuracy"] == 1 and result["f1"] == 1 and result["roc_auc"] == 1
    with pytest.raises(ValueError, match="sample labels"):
        evaluate_classification({"classification_proba": probabilities}, {"y": np.ones((2, 2))}, ["accuracy"])


def test_forecast_two_scales_known_future_counts_and_bindings(tmp_path):
    from ai4ts.data_protocols.preparation.scaling import fit_scaler, state_sha256

    scaler = fit_scaler([[0, 0, 0], [2, 20, 200]], ["a", "b", "c"])
    future = np.array([[[0.0, 0.0], [np.nan, 1.0], [2.0, 2.0]]])
    valid = np.array([[[1, 1], [1, 1], [0, 0]]])
    predicted = {"forecasting": future + 1}
    gt = {
        "X_pred": future,
        "X_pred_valid_mask": valid,
        "scaler_state": scaler,
        "target_features": ["c", "a"],
        "X_ori": np.ones((1, 16, 3)) * 999,
        "indicating_mask": np.zeros((1, 16, 3)),
    }
    result = evaluate_forecasting(predicted, gt, ["mae", "mse", "rmse"])
    assert result["standardized"]["mae"] == 1 and result["scored_positions"] == 3
    assert result["raw"]["mae"] == 34 and result["raw"]["mse"] == 10002 / 3
    assert [v["scored_positions"] for v in result["per_target"]] == [1, 2]
    path = tmp_path / "future.h5"
    save_dict_into_h5({k: v for k, v in gt.items() if k not in ("scaler_state", "target_features")}, str(path))
    state = {
        "version": 1,
        "task": "forecasting",
        "roles": {"sample_id_col": None, "timestamp_col": None, "label_col": None, "feature_cols": ["a", "b", "c"]},
        "window_size": 16,
        "n_pred_steps": 3,
        "target_features": ["c", "a"],
        "preprocessing": "standard-v1",
        "scaler_state": scaler,
        "training_sha256": "0" * 64,
        "training_source_sha256": "1" * 64,
    }
    with h5py.File(path, "a") as handle:
        handle.attrs["scaler_state"] = json.dumps(scaler)
        handle.attrs["task_state"] = json.dumps(state)
        handle.attrs["pypots_binding"] = json.dumps(
            {
                "task": "forecasting",
                "task_state_sha256": state_sha256(state),
                "preprocessing": "standard-v1",
                "scaler_sha256": state_sha256(scaler),
                "feature_columns": ["a", "b", "c"],
                "target_features": ["c", "a"],
                "n_pred_steps": 3,
            }
        )
    assert compute_metrics("forecasting", predicted, path, ["mae", "mse", "rmse"]) == result
    with h5py.File(path, "a") as handle:
        state["target_features"] = ["a", "c"]
        handle.attrs["task_state"] = json.dumps(state)
    with pytest.raises(ValueError, match="binding"):
        load_imputation_ground_truth(path)
    with pytest.raises(ValueError, match="X_pred"):
        evaluate_forecasting(predicted, {"X_ori": future}, ["mae"])
    with pytest.raises(ValueError, match="shapes"):
        evaluate_forecasting(predicted, dict(gt, X_pred=future[:, :2]), ["mae"])
    unknown = evaluate_forecasting(predicted, {"X_pred": future * np.nan}, ["mae"])
    assert unknown["mae"] is None and unknown["status"] == "not_evaluated"
    with pytest.raises(ValueError, match="validity"):
        evaluate_forecasting(predicted, dict(gt, X_pred_valid_mask=np.ones((1, 2, 2))), ["mae"])
