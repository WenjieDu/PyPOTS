"""Synthetic plot checks collected through tests/utils/visual.py."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pypots.utils import visual


class PlotArtistChecks:
    def test_representation_keeps_two_coordinates(self, monkeypatch):
        monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
        points = [[4, 3], [1, 2], [5, -1]]
        fig, ax = plt.subplots()
        ax.grid(False, axis="x")
        ax.grid(True, axis="y")
        ax.margins(x=0.2)
        before = plt.rcParams.copy()
        assert visual.plot_representation(points, ax=ax) is fig
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), points)
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("Dimension 1", "Dimension 2")
        assert ax.get_aspect() == "auto"
        assert not any(line.get_visible() for line in ax.get_xgridlines())
        assert all(line.get_visible() for line in ax.get_ygridlines())
        assert ax.margins()[0] == 0.2
        assert not fig.legends
        assert plt.rcParams.copy() == before

    @pytest.mark.parametrize("scale", [1.0, 1e20])
    def test_representation_projects_classes_together(self, scale):
        from matplotlib.colors import to_rgb
        from sklearn.decomposition import PCA

        vectors = np.array([[1, 2, 4], [2, 0, 1], [4, 1, 3], [3, 6, 2]], dtype=np.float32) * scale
        labels = np.array(["walk", "rest", "walk", "rest"])
        pca = PCA(n_components=2, svd_solver="full")
        expected = pca.fit_transform(vectors.astype(float))
        fig = visual.plot_representation({"representation": vectors}, labels=labels)
        ax = fig.axes[0]
        (dots,) = ax.collections
        offsets = dots.get_offsets()
        for handle, label in zip(fig.legends[0].get_lines(), ["rest", "walk"]):
            group = offsets[np.all(dots.get_facecolors()[:, :3] == to_rgb(handle.get_color()), axis=1)]
            target = expected[labels == label]
            np.testing.assert_allclose(group[group[:, 0].argsort()], target[target[:, 0].argsort()])
        assert [t.get_text() for t in fig.legends[0].texts] == ["Class rest", "Class walk"]
        assert ax.get_xlabel() == f"PC 1 ({pca.explained_variance_ratio_[0]:.1%})"
        assert ax.get_ylabel() == f"PC 2 ({pca.explained_variance_ratio_[1]:.1%})"
        assert ax.get_aspect() == 1 and ax.get_adjustable() == "datalim"
        assert all(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())
        np.testing.assert_allclose(dots.get_edgecolors()[0, :3], 1)
        assert dots.get_linewidths()[0] > 0

    def test_representation_mixes_classes_reproducibly(self):
        points = np.random.default_rng(7).normal(size=(10000, 2))
        labels = 3 * np.arange(len(points)) // len(points)
        small = visual.plot_representation(points[:120]).axes[0].collections[0]
        first = visual.plot_representation(points, labels=labels).axes[0].collections[0]
        second = visual.plot_representation(points, labels=labels).axes[0].collections[0]
        np.testing.assert_array_equal(first.get_offsets(), second.get_offsets())
        assert len(np.unique(first.get_facecolors()[:100], axis=0)) == 3
        assert first.get_sizes()[0] < small.get_sizes()[0]
        assert first.get_alpha() < small.get_alpha()

    def test_representation_changes_marker_when_colors_repeat(self):
        points = np.column_stack([np.arange(14), np.arange(14)])
        fig = visual.plot_representation(points, labels=np.arange(14))
        dots = fig.axes[0].collections[0]
        order = dots.get_offsets()[:, 0].argsort()
        np.testing.assert_array_equal(dots.get_facecolors()[order[0]], dots.get_facecolors()[order[8]])
        assert dots.get_paths()[order[0]] != dots.get_paths()[order[8]]

    def test_representation_rejects_mixed_label_types(self):
        with pytest.raises(ValueError):
            visual.plot_representation([[1, 2], [3, 4]], labels=[1, "1"])

    @pytest.mark.parametrize(
        ("result", "labels", "message"),
        [
            ({}, None, "representation"),
            (np.zeros((2, 3, 4)), None, "full_series"),
            (np.empty((0, 2)), None, "shape"),
            ([[1], [2]], None, "shape"),
            ([[1, np.nan]], None, "finite"),
            ([[1, 2, 3]], None, "distinct"),
            (np.ones((3, 4)), None, "distinct"),
            ([[1, 2], [3, 4]], [0], "one class label"),
        ],
    )
    def test_representation_validation(self, result, labels, message):
        with pytest.raises(ValueError, match=message):
            visual.plot_representation(result, labels=labels)

    def test_plot_confusion_matrix(self, monkeypatch):
        monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
        fig, ax = plt.subplots()
        before = plt.rcParams.copy()
        labels = ["walk", "rest", "run", "bike"]
        result = {"classification": np.array(["rest", "rest", "run", "walk"])}
        truth = ["walk", "rest", "walk", "walk"]

        assert visual.plot_confusion_matrix(truth, result, labels=labels, ax=ax) is fig
        assert plt.rcParams.copy() == before
        np.testing.assert_array_equal(ax.images[0].get_array(), [[1, 1, 1, 0], [0, 1, 0, 0], [0] * 4, [0] * 4])
        assert [tick.get_text() for tick in ax.get_xticklabels()] == labels
        assert [tick.get_text() for tick in ax.get_yticklabels()] == labels
        assert ax.get_xlabel() == "Predicted label"
        assert ax.get_ylabel() == "True label"
        np.testing.assert_array_equal(fig.axes[1].get_yticks(), [0, 1])

    @pytest.mark.parametrize(
        ("normalize", "expected"),
        [
            ("true", [[1 / 3, 2 / 3], [0, 1]]),
            ("pred", [[1, 2 / 3], [0, 1 / 3]]),
            ("all", [[0.25, 0.5], [0, 0.25]]),
        ],
    )
    def test_confusion_matrix_normalization(self, normalize, expected):
        fig = visual.plot_confusion_matrix([0, 0, 0, 1], [0, 1, 1, 1], normalize=normalize)
        image = fig.axes[0].images[0]
        np.testing.assert_allclose(image.get_array(), expected)
        assert image.get_clim() == (0, 1)

    def test_confusion_matrix_requires_class_labels(self):
        with pytest.raises(ValueError, match="classification"):
            visual.plot_confusion_matrix([0, 1], {"classification_proba": [[0.8, 0.2], [0.4, 0.6]]})
        with pytest.raises(ValueError, match="labels"):
            visual.plot_confusion_matrix([0, 1], [0, 2], labels=[0, 1])
        with pytest.raises(ValueError, match="labels"):
            visual.plot_confusion_matrix([0, 1], [0, 1], labels=[0, 0, 1])
        with pytest.raises(ValueError, match="at least one"):
            visual.plot_confusion_matrix([], [])

    @pytest.mark.parametrize("pos_label", [0, 1])
    def test_binary_classification_curves(self, pos_label, monkeypatch):
        from sklearn.metrics import auc, precision_recall_curve, roc_curve

        monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
        truth = np.array([1, 0, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.4, 0.4, 0.1])
        proba = np.column_stack([1 - scores, scores])
        result = {"classification": proba.argmax(axis=1), "classification_proba": proba}
        fig, (roc, pr) = plt.subplots(1, 2)
        before = plt.rcParams.copy()
        assert visual.plot_roc_curve(truth, result, pos_label=pos_label, ax=roc) is fig
        assert visual.plot_precision_recall_curve(truth, result, pos_label=pos_label, ax=pr) is fig
        assert plt.rcParams.copy() == before

        fpr, tpr, _ = roc_curve(truth, proba[:, pos_label], pos_label=pos_label)
        precision, recall, _ = precision_recall_curve(truth, proba[:, pos_label], pos_label=pos_label)
        np.testing.assert_allclose(roc.lines[0].get_data(), [fpr, tpr])
        np.testing.assert_allclose(pr.lines[0].get_data(), [recall, precision])
        np.testing.assert_allclose(roc.lines[1].get_data(), [[0, 1], [0, 1]])
        np.testing.assert_allclose(pr.lines[1].get_ydata(), np.mean(truth == pos_label))
        assert (roc.get_xlabel(), roc.get_ylabel()) == ("False positive rate", "True positive rate")
        assert (pr.get_xlabel(), pr.get_ylabel()) == ("Recall", "Precision")
        assert f"AUC = {auc(fpr, tpr):.3f}" in roc.get_title(loc="left")
        assert f"AUC = {auc(recall, precision):.3f}" in pr.get_title(loc="left")

    @pytest.mark.parametrize("plot", [visual.plot_roc_curve, visual.plot_precision_recall_curve])
    def test_binary_curve_scores(self, plot):
        scores = np.array([0.1, 0.6, 0.4, 0.8])
        truth = [0, 0, 1, 1]
        vector = plot(truth, scores)
        column = plot(truth, scores[:, None])
        matrix = plot(truth, np.column_stack([1 - scores, scores]))
        np.testing.assert_allclose(vector.axes[0].lines[0].get_data(), column.axes[0].lines[0].get_data())
        np.testing.assert_allclose(vector.axes[0].lines[0].get_data(), matrix.axes[0].lines[0].get_data())
        with pytest.raises(ValueError, match="classification_proba"):
            plot(truth, {"classification": truth})
        with pytest.raises(ValueError, match="two classes"):
            plot([0] * 4, scores)
        with pytest.raises(ValueError, match="two classes"):
            plot([0, 1, 2, 2], scores)
        with pytest.raises(ValueError, match="pos_label"):
            plot(truth, scores, pos_label=2)
        with pytest.raises(ValueError, match="two-column"):
            plot(truth, np.ones((4, 3)))
        with pytest.raises(ValueError, match="single vector"):
            plot([-1, -1, 1, 1], np.column_stack([1 - scores, scores]))
        with pytest.raises(ValueError, match="NaN"):
            plot(truth, [0.2, 0.3, np.nan, 0.4])

    def test_plot_forecast_facets(self, monkeypatch):
        monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
        history = np.arange(12).reshape(2, 3, 2)
        forecast = np.arange(8).reshape(2, 2, 2)
        fig, axes = plt.subplots(2, 2)
        before = plt.rcParams.copy()

        assert visual.plot_forecast(history, forecast, forecast + 1, sample_idx=[1, 0], axes=axes) is fig
        assert len(fig.axes) == 4
        first = axes[0, 0]
        assert first.get_title(loc="left") == "Sample 1 · Feature 0"
        assert first.get_xlabel() == "Time step"
        assert [line.get_label() for line in first.lines] == ["History", "Forecast", "Ground truth"]
        np.testing.assert_array_equal(first.lines[0].get_xdata(), [-3, -2, -1])
        np.testing.assert_array_equal(first.lines[0].get_ydata(), history[1, :, 0])
        # Future lines start at the last history step so the forecast continues the history.
        np.testing.assert_array_equal(first.lines[2].get_xdata(), [-1, 0, 1])
        assert first.lines[2].get_ydata()[0] == history[1, -1, 0]
        np.testing.assert_array_equal(axes[1, 1].lines[1].get_ydata()[1:], forecast[0, :, 1])
        assert plt.rcParams.copy() == before

    @pytest.mark.parametrize("lifts", [False, True])
    def test_plot_forecast_sample_interval(self, lifts):
        samples = np.array([[[[0], [2]], [[2], [4]], [[4], [6]]]])
        result = {"forecasting": samples}
        if lifts:
            result = {"forecasting": np.array([[[1], [3]]]), "forecasting_samples": samples}

        fig = visual.plot_forecast([0, 1], result, interval=(0.25, 0.75))
        ax = fig.axes[0]
        np.testing.assert_array_equal(ax.lines[1].get_ydata()[1:], [1, 3] if lifts else [2, 4])
        band = ax.collections[0]
        assert band.get_label() == "25%–75% sample quantiles"
        assert set(band.get_paths()[0].vertices[:, 1]) == {1, 3, 5}

    def test_plot_forecast_explicit_quantiles(self):
        fig = visual.plot_forecast([1, 2], quantiles={0.9: [5, 6], 0.1: [1, 2], 0.5: [3, 4]})
        ax = fig.axes[0]
        np.testing.assert_array_equal(ax.lines[1].get_ydata()[1:], [3, 4])
        assert ax.collections[0].get_label() == "10%–90% quantiles"
        with pytest.raises(ValueError, match="ground_truth"):
            visual.plot_forecast([1, 2], [3, 4], [5])

    def test_plot_forecast_one_step_quantile_interval(self):
        fig = visual.plot_forecast([1, 2], quantiles={0.1: [2], 0.9: [4]})
        ax = fig.axes[0]
        assert len(ax.lines) == 1
        np.testing.assert_array_equal(ax.collections[0].get_segments(), [[[0, 2], [0, 4]]])

    @pytest.mark.parametrize("lifts", [False, True])
    def test_plot_imputation_uncertainty(self, lifts):
        draws = np.array([[[[1], [2], [5]], [[1], [4], [5]], [[1], [6], [5]]]])
        imputation = {"imputation": draws}
        if lifts:
            imputation = {"imputation": np.array([[[1], [5], [5]]]), "imputation_samples": draws}

        fig, ax = plt.subplots()
        before = plt.rcParams.copy()
        assert visual.plot_imputation_uncertainty([1, np.nan, 5], imputation, interval=(0.25, 0.75), ax=ax) is fig
        assert len(fig.axes) == 1
        assert ax.get_xlabel() == "Time step"
        lines = {line.get_label(): line for line in ax.lines}
        assert lines["Observed"].get_marker() == "o"
        np.testing.assert_array_equal(lines["Imputed"].get_ydata(), [1, 5 if lifts else 4, 5])
        np.testing.assert_array_equal(lines["Observed"].get_xdata(), [0, 2])
        assert ax.collections[0].get_label() == "25%–75% sample quantiles"
        vertices = ax.collections[0].get_paths()[0].vertices
        assert set(vertices[vertices[:, 0] == 1, 1]) == {3, 5}
        assert plt.rcParams.copy() == before

    def test_plot_imputation_error_by_gap(self):
        target = [1, 2, np.nan, 4, 5]
        imputed = [2, 5, np.nan, 9, 20]
        mask = [1, 1, 0, 1, 0]
        fig, ax = plt.subplots()
        before = plt.rcParams.copy()
        assert visual.plot_imputation_error_by_gap(target, imputed, mask, ax=ax) is fig
        assert [bar.get_height() for bar in ax.patches] == [5, 2]
        assert ax.get_ylabel() == "MAE"
        assert ax.get_xlabel() == "Gap length (steps)"
        assert plt.rcParams.copy() == before
        with pytest.raises(ValueError, match="finite"):
            visual.plot_imputation_error_by_gap(target, imputed, [1, 1, 1, 1, 0])
        empty = visual.plot_imputation_error_by_gap(target, imputed, np.zeros(5))
        assert len(empty.axes[0].patches) == 0

    def test_plot_imputer_comparison(self):
        observed = [[0, 1], [0, np.nan], [0, 3]]
        estimates = {"Method A": [[0, 1], [0, 1], [0, 3]], "Method B": [[0, 1], [0, 2], [0, 3]]}
        truth = [[0, 1], [0, 2.5], [0, 3]]
        fig, ax = plt.subplots()
        before = plt.rcParams.copy()
        assert visual.plot_imputer_comparison(observed, estimates, ground_truth=truth, feature_idx=1, ax=ax) is fig
        assert len(fig.axes) == 1
        labelled = [line for line in ax.lines if not line.get_label().startswith("_")]
        assert [line.get_label() for line in labelled] == ["Method A", "Method B", "Ground truth", "Observed"]
        # Every step touches the single gap here, so each imputer is drawn across the whole series.
        np.testing.assert_array_equal(labelled[1].get_ydata(), [1, 2, 3])
        np.testing.assert_array_equal(labelled[3].get_xdata(), [0, 2])
        assert ax.get_xlabel() == "Time step"
        assert plt.rcParams.copy() == before

    @pytest.mark.parametrize(("direction", "best"), [("minimize", [2, 1, 1]), ("maximize", [2, 2, 3])])
    def test_optimization_history(self, direction, best, monkeypatch):
        import optuna

        study = optuna.create_study(direction=direction)
        study.tell(study.ask(), 2.0)
        study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
        trial = study.ask()
        trial.report(-1, step=0)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        study.tell(study.ask(), 1.0)
        study.tell(study.ask(), np.inf)
        study.tell(study.ask(), 3.0)
        monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
        fig, ax = plt.subplots()
        before = plt.rcParams.copy()
        assert visual.plot_hpo_history(study, ax=ax) is fig
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[0, 2], [3, 1], [5, 3]])
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 3, 5])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), best)
        assert ax.lines[0].get_drawstyle() == "steps-post"
        assert ax.lines[0].get_label() == "Best finite value so far"
        assert plt.rcParams.copy() == before

    def test_param_importances(self):
        from optuna.importance import FanovaImportanceEvaluator, get_param_importances

        from tests.utils.visual_cases import example_study

        study = example_study(24)
        expected = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=7))
        fig, ax = plt.subplots()
        ax.grid(False)
        before = plt.rcParams.copy()
        assert visual.plot_hpo_param_importances(study, seed=7, ax=ax) is fig
        assert not any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())
        assert [label.get_text() for label in ax.get_yticklabels()] == list(reversed(expected))
        np.testing.assert_allclose([bar.get_width() for bar in ax.patches], list(reversed(expected.values())))
        assert plt.rcParams.copy() == before

    def test_param_importances_ignore_infinite_trial(self):
        import optuna
        from optuna.distributions import IntDistribution
        from optuna.trial import create_trial

        study = optuna.create_study()
        for width, value in ((1, 3.0), (2, 1.0)):
            study.add_trial(
                create_trial(params={"width": width}, distributions={"width": IntDistribution(1, 2)}, value=value)
            )
        study.add_trial(create_trial(value=np.inf))

        ax = visual.plot_hpo_param_importances(study).axes[0]
        assert all(line.get_visible() for line in ax.get_xgridlines())
        assert [label.get_text() for label in ax.get_yticklabels()] == ["width"]
        assert ax.patches[0].get_width() == pytest.approx(1.0)
        assert len(study.trials) == 3

    def test_hpo_plot_validation(self):
        import optuna

        from pypots.hpo import HPOResult

        with pytest.raises(TypeError, match="HPOResult with a study"):
            visual.plot_hpo_history(HPOResult(None, None, None, [], None, True))
        with pytest.raises(ValueError, match="single-objective"):
            visual.plot_hpo_param_importances(optuna.create_study(directions=["minimize", "maximize"]))
        study = optuna.create_study()
        with pytest.raises(ValueError, match="completed trial"):
            visual.plot_hpo_history(study)
        study.tell(study.ask(), 1.0)
        with pytest.raises(ValueError, match="distinct"):
            visual.plot_hpo_param_importances(study)
        study.tell(study.ask(), 2.0)
        with pytest.raises(ValueError, match="shared parameter"):
            visual.plot_hpo_param_importances(study)

    def test_training_curves_get_one_panel_for_each_name(self):
        from tests.utils.visual_cases import example_history

        history = example_history(training_loss=[1.0, None, 0.4, 0.3])
        fig, axes = plt.subplots(2, 1)
        before = plt.rcParams.copy()
        assert visual.plot_training_curves(history, axes=axes) is fig
        assert [ax.get_ylabel() for ax in axes] == ["MAE", "MSE"]
        np.testing.assert_array_equal(axes[0].lines[0].get_xdata(), history["epoch"])
        np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), [1.0, np.nan, 0.4, 0.3])
        np.testing.assert_array_equal(axes[1].lines[0].get_ydata(), history["validation_metric"])
        assert [ax.lines[1].get_xdata()[0] for ax in axes] == [3, 3]
        assert [t.get_text() for t in fig.legends[0].texts] == ["Training", "Best epoch", "Validation"]
        assert plt.rcParams.copy() == before

        fig = visual.plot_training_curves(example_history(validation_metric_name="MAE"))
        (ax,) = fig.axes
        assert [line.get_label() for line in ax.lines] == ["Training", "Validation", "Best epoch"]

    def test_training_curves_without_validation(self):
        from tests.utils.visual_cases import example_history

        history = example_history(validation_metric_name=None, validation_metric=[None] * 4, best_epoch=None)
        (ax,) = visual.plot_training_curves(history).axes
        assert [line.get_label() for line in ax.lines] == ["Training"]
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("Epoch", "MAE")

    def test_training_curves_validation(self):
        from tests.utils.visual_cases import example_history

        with pytest.raises(ValueError, match="trained in this session"):
            visual.plot_training_curves(object())
        with pytest.raises(ValueError, match="one 'training_loss' value"):
            visual.plot_training_curves(example_history(training_loss=[1.0]))
        with pytest.raises(ValueError, match="no finite values"):
            visual.plot_training_curves(example_history(training_loss=[None] * 4, validation_metric=[None] * 4))

    def test_plots_from_hpo_result(self):
        from pypots import hpo

        class Model:
            def __init__(self, width):
                self.width = width

            def fit(self, train_set, val_set):
                self.best_loss = abs(self.width - 2)

        result = hpo.optimize(
            Model,
            task="imputation",
            train_set={},
            val_set={},
            search_space={"width": {"type": "categorical", "choices": [1, 2, 4]}},
            sampler="Grid",
            n_trials=3,
        )
        fig, (history, importance) = plt.subplots(1, 2)
        assert visual.plot_hpo_history(result, ax=history) is fig
        assert visual.plot_hpo_param_importances(result, ax=importance) is fig
        assert history.lines[0].get_ydata()[-1] == result.best_metric
        assert importance.get_yticklabels()[0].get_text() == "width"
        assert importance.patches[0].get_width() == pytest.approx(1.0)
