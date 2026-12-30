"""Small example inputs shared by the visualization tests."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np

from pypots.utils import visual


def example_study(n_trials):
    import optuna

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7))
    for _ in range(n_trials):
        trial = study.ask()
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        layers = trial.suggest_int("n_layers", 1, 6)
        dropout = trial.suggest_float("dropout", 0, 0.5)
        study.tell(trial, np.log10(lr / 0.001) ** 2 + 0.05 * (layers - 3) ** 2 + dropout**2)
    return study


def example_history(**changes):
    return {
        "training_loss_name": "MAE",
        "validation_metric_name": "MSE",
        "epoch": [1, 2, 3, 4],
        "training_loss": [1.0, 0.6, 0.4, 0.3],
        "validation_metric": [0.9, 0.7, 0.5, 0.6],
        "best_epoch": 3,
        **changes,
    }


def example_plots():
    study = example_study(8)
    observed = np.array([0.0, 1.0, np.nan, np.nan, 2.0, 3.0])
    truth = np.array([0.0, 1.0, 1.5, 1.2, 2.0, 3.0])
    draws = np.stack([np.where(np.isnan(observed), truth + offset, observed) for offset in [-0.4, 0.1, 0.6]])
    dataset = np.stack([observed, np.roll(observed, 1)], axis=-1)
    cluster = {0: {0: [truth, truth + 0.5]}, 1: {0: [truth + 1.5, truth + 1.8]}}
    return [
        (visual.plot_anomalies, (truth, [0.1, 0.2, 0.8, 0.6, 0.4, 0.1], 0.5), {"true_anomalies": [0, 1, 1, 0, 0, 0]}),
        (visual.plot_attention, (np.arange(6), np.arange(36).reshape(6, 6) / 36), {}),
        (visual.plot_cluster_means, (visual.clustering.get_cluster_means(cluster),), {}),
        (visual.plot_clusters, (cluster,), {}),
        (visual.plot_co_missingness, (dataset,), {}),
        (visual.plot_confusion_matrix, ([0, 0, 1, 1], [0, 1, 1, 1]), {}),
        (visual.plot_roc_curve, ([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.8]), {}),
        (visual.plot_precision_recall_curve, ([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.8]), {}),
        (visual.plot_representation, ([[0, 1], [1, 2], [3, 0], [4, 1]],), {"labels": [0, 0, 1, 1]}),
        (visual.plot_forecast, (observed, draws[None, :, -3:, None], truth[-3:]), {}),
        (visual.plot_gap_lengths, (dataset,), {}),
        (visual.plot_imputation_error_by_gap, (truth, draws[0], np.isnan(observed)), {}),
        (visual.plot_imputation_uncertainty, (observed, draws[None, :, :, None]), {}),
        (
            visual.plot_imputer_comparison,
            (observed, {"Method A": draws[0], "Method B": draws[2]}),
            {"ground_truth": truth},
        ),
        (visual.plot_missing_rate, (dataset,), {}),
        (visual.plot_missingness, (~np.isnan(dataset),), {}),
        (visual.plot_training_curves, (example_history(),), {}),
        (visual.plot_hpo_history, (study,), {}),
        (visual.plot_hpo_param_importances, (study,), {}),
    ]


def invalid_plot_calls():
    # Each call reaches a specific public validation error.
    import pytest

    draws = np.ones((1, 2, 2, 1))
    point = [1, 2]
    quantiles = {0.1: point, 0.9: point}
    return [
        pytest.param(
            visual.data.plot_data, (np.ones((2, 1)), None, None), {}, AssertionError, "3D array", id="legacy-shape"
        ),
        pytest.param(
            visual.plot_attention, ([0], np.ones(2)), {}, AssertionError, "two-dimensional", id="attention-shape"
        ),
        pytest.param(
            visual.plot_attention, ([0], np.ones((1, 1))), {"style": "classic"}, ValueError, "style must", id="style"
        ),
        pytest.param(visual.plot_clusters, ({0: {}},), {}, ValueError, "cluster and variable", id="empty-clusters"),
        pytest.param(
            visual.plot_cluster_means, ({},), {}, ValueError, "at least one variable", id="empty-cluster-means"
        ),
        pytest.param(visual.plot_missingness, (np.empty((0, 2)),), {}, ValueError, "nonempty", id="empty-mask"),
        pytest.param(visual.plot_missingness, ([1, 0],), {}, ValueError, "invalid shape", id="mask-shape"),
        pytest.param(
            visual.plot_missingness, ([[1], [0]],), {"time": [1]}, ValueError, "one coordinate", id="time-shape"
        ),
        pytest.param(
            visual.plot_missingness, ([[1], [0]],), {"axes": [1, 2]}, ValueError, "distinct Axes", id="axes-type"
        ),
        pytest.param(
            visual.plot_forecast,
            (point, {"forecasting": draws, "forecasting_samples": draws}),
            {},
            ValueError,
            "only one input",
            id="duplicate-draws",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, draws),
            {"quantiles": quantiles},
            ValueError,
            "either explicit quantiles",
            id="mixed-uncertainty",
        ),
        pytest.param(
            visual.plot_forecast, (point,), {"quantiles": {0.1: point}}, ValueError, "at least two", id="one-quantile"
        ),
        pytest.param(
            visual.plot_forecast,
            (point,),
            {"quantiles": {-0.1: point, 0.9: point}},
            ValueError,
            "between 0 and 1",
            id="quantile-level",
        ),
        pytest.param(
            visual.plot_forecast,
            (point,),
            {"quantiles": {0.1: point, 0.9: [2]}},
            ValueError,
            "share the same shape",
            id="quantile-shape",
        ),
        pytest.param(visual.plot_forecast, (point,), {}, ValueError, "Provide a forecast", id="missing-forecast"),
        pytest.param(
            visual.plot_forecast, ([[1, 2], [2, 3]], point), {}, ValueError, "sample and feature", id="history-shape"
        ),
        pytest.param(
            visual.plot_forecast,
            (point, [1]),
            {"quantiles": quantiles},
            ValueError,
            "point forecast must match",
            id="point-shape",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, draws),
            {"interval": (0.8, 0.2)},
            ValueError,
            "increasing probabilities",
            id="interval",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, point),
            {"sample_idx": [-1]},
            ValueError,
            "valid sample indices",
            id="sample-index",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, point),
            {"sample_idx": [0.5]},
            ValueError,
            "valid sample indices",
            id="sample-type",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, point),
            {"sample_idx": []},
            ValueError,
            "valid sample indices",
            id="sample-empty",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, point),
            {"sample_idx": [[0]]},
            ValueError,
            "valid sample indices",
            id="sample-shape",
        ),
        pytest.param(
            visual.plot_forecast,
            (point, {"forecasting_samples": draws}),
            {},
            KeyError,
            "forecasting",
            id="forecast-key",
        ),
        pytest.param(
            visual.plot_imputation_uncertainty, (point, point), {}, ValueError, "Draws must have", id="draw-axis"
        ),
        pytest.param(
            visual.plot_imputation_uncertainty,
            (point, np.ones((1, 0, 2, 1))),
            {},
            ValueError,
            "nonempty shape",
            id="empty-draws",
        ),
        pytest.param(
            visual.plot_imputation_uncertainty,
            ([1], draws),
            {},
            ValueError,
            "match the observed",
            id="imputation-shape",
        ),
        pytest.param(visual.plot_imputation_uncertainty, (point, {}), {}, KeyError, "imputation", id="imputation-key"),
        pytest.param(
            visual.plot_imputation_error_by_gap,
            (point, [1], point),
            {},
            ValueError,
            "imputed must match",
            id="mae-shape",
        ),
        pytest.param(
            visual.plot_imputation_error_by_gap, (point, point, [1, 2]), {}, ValueError, "0 or 1", id="mae-mask"
        ),
        pytest.param(
            visual.plot_imputer_comparison, (point, {}), {}, ValueError, "at least one imputation", id="empty-imputers"
        ),
        pytest.param(
            visual.plot_imputer_comparison, ([], {"Method": []}), {}, ValueError, "nonempty shape", id="empty-series"
        ),
        pytest.param(visual.plot_anomalies, (point, [0]), {}, ValueError, "one value per time step", id="score-shape"),
        pytest.param(
            visual.plot_anomalies, (point, point, np.inf), {}, ValueError, "threshold must be finite", id="threshold"
        ),
        pytest.param(
            visual.plot_anomalies,
            (point,),
            {"predicted_anomalies": {}},
            KeyError,
            "anomaly_detection",
            id="anomaly-key",
        ),
    ]


def shared_legend_example(manual_axes):
    fig = plt.figure(figsize=(5, 4))
    if manual_axes:
        axes = [fig.add_axes([0.15, 0.08, 0.35, 0.8]), fig.add_axes([0.55, 0.08, 0.35, 0.8])]
    else:
        axes = fig.subplots(1, 2)
    history = [[0, 4], [1, 2], [2, 1]]
    forecast = [[3, 0], [4, 1]]
    visual.plot_forecast(history, forecast, [[2, 1], [3, 2]], axes=axes)
    fig.canvas.draw()

    assert len(fig.legends) == 1
    assert [text.get_text() for text in fig.legends[0].texts] == ["History", "Forecast", "Ground truth"]
    bbox = fig.legends[0].get_window_extent()
    assert fig.bbox.contains(bbox.x0, bbox.y0)
    assert fig.bbox.contains(bbox.x1, bbox.y1)
    for ax in axes:
        assert ax.get_legend() is None
        assert bbox.y1 < ax.get_tightbbox(fig.canvas.get_renderer()).y0
    return fig


def anomaly_overlap_example():
    fig = visual.plot_anomalies([1, 2, 3, 4], [0.1, 0.7, 0.8, 0.1], 0.5, true_anomalies=[0, 0, 1, 1])
    fig.canvas.draw()
    for ax in fig.axes:
        true, predicted = ax.patches
        true_box, predicted_box = true.get_extents(), predicted.get_extents()
        assert true_box.x0 < predicted_box.x1
        assert predicted_box.x0 < true_box.x1
        # Truth washes the full panel height; the prediction is an opaque strip along the baseline.
        panel = ax.get_window_extent()
        assert true_box.y0 <= panel.y0 + 1 and true_box.y1 >= panel.y1 - 1
        assert predicted_box.y1 < panel.y0 + 0.1 * panel.height
        assert true.get_facecolor()[-1] < 0.5
        assert predicted.get_facecolor()[-1] == 1
        assert true.get_facecolor()[:3] != predicted.get_facecolor()[:3]
    return fig
