"""
Test cases for the functions in package `pypots.utils.visual`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.stats as st

from pypots.utils import visual
from pypots.utils.visual.attention_map import plot_attention
from pypots.utils.visual.clustering import plot_cluster_means, plot_clusters
from pypots.utils.visual.data import plot_data, plot_missingness
from tests.utils import visual_checks
from tests.utils.visual_cases import (
    anomaly_overlap_example,
    example_plots,
    invalid_plot_calls,
    shared_legend_example,
)
from tests.utils.visual_models import MODEL_PLOTS

matplotlib.use("Agg")
pytestmark = pytest.mark.xdist_group(name="utils-visualization")
REVIEW_DPI = 120
TestPlotArtists = visual_checks.PlotArtistChecks


@pytest.fixture(scope="module", autouse=True)
def review_directory():
    from tests.global_test_config import RESULT_SAVING_DIR

    directory = Path(RESULT_SAVING_DIR) / "visualization"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def save_review_image(directory, name, figure):
    figure.savefig(directory / f"{name}.png", dpi=REVIEW_DPI)


@pytest.fixture(autouse=True)
def close_figures():
    with plt.rc_context():
        yield
    plt.close("all")


@pytest.mark.parametrize(("n_rows", "n_cols"), [(1, 3), (3, 1), (1, 1)])
def test_plot_data_single_row_or_column(n_rows, n_cols):
    original = np.arange(12, dtype=float).reshape(1, 4, 3)
    observed = original.copy()
    observed[:, 1, :] = np.nan

    plot_data(observed, original, original, sample_idx=0, n_rows=n_rows, n_cols=n_cols)

    axes = plt.gcf().axes
    assert len(axes) == n_rows * n_cols
    for ax in axes:
        assert len(ax.lines) == 3
        assert [line.get_marker() for line in ax.lines[:2]] == ["x", "o"]


@pytest.mark.parametrize(
    ("n_features", "expected"),
    [
        # the last panel of the bottom row is empty
        (5, [["", "", "time"], ["time", "time", ""]]),
        # more features than panels
        (7, [["", "", ""], ["time", "time", "time"]]),
        # fewer features than columns
        (2, [["time", "time", ""], ["", "", ""]]),
    ],
)
def test_plot_data_labels_time_on_lowest_panels(n_features, expected):
    values = np.arange(4 * n_features, dtype=float).reshape(1, 4, n_features)

    plot_data(values, values, values, sample_idx=0, n_rows=2, n_cols=3)

    xlabels = [[ax.get_xlabel() for ax in row] for row in np.reshape(plt.gcf().axes, (2, 3))]
    assert xlabels == expected


@pytest.mark.parametrize("batched", [False, True])
def test_plot_missingness_defaults(batched):
    mask = np.ones((48, 2), dtype=bool)
    mask[:2, 1] = False
    fig = plot_missingness(mask[None, ...] if batched else mask, sample_idx=0)
    arrival, lengths = fig.axes
    np.testing.assert_array_equal(arrival.collections[0].get_offsets()[:, 0], np.arange(48))
    np.testing.assert_array_equal(arrival.collections[1].get_offsets()[:, 0], np.arange(2, 48))
    assert arrival.get_xlim() == (-1, 48)
    assert arrival.get_xlabel() == "Time"
    assert sum(patch.get_height() for patch in lengths.patches) == 2
    assert lengths.patches[0].get_x() == 0
    assert lengths.patches[-1].get_x() + lengths.patches[-1].get_width() == 48
    assert lengths.get_xlabel() == "Sequence length"


def test_plot_missingness_custom_histogram_and_time():
    fig = plot_missingness(np.ones((4, 1), dtype=int), 2, 5, time=[10, 12, 13, 20])
    arrival, lengths = fig.axes
    np.testing.assert_array_equal(arrival.collections[0].get_offsets()[:, 0], [10, 12, 13, 20])
    assert lengths.patches[0].get_x() == 2
    assert lengths.patches[-1].get_x() + lengths.patches[-1].get_width() == 5
    assert sum(patch.get_height() for patch in lengths.patches) == 1


def test_plot_missingness_requires_observation_mask():
    with pytest.raises(ValueError, match="0 or 1"):
        plot_missingness(np.array([[1.0], [np.nan]]))


def test_plot_clusters(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
    fig = plot_clusters({0: {0: [[1, np.nan, 3], [2, 3, 4]], 1: [[5, 6, 7]]}})
    assert len(fig.axes) == 2
    first, second = fig.axes
    assert first.get_title(loc="left") == "Cluster 0"
    # Members take their cluster's color.
    assert {line.get_color() for line in fig.axes[0].lines} == {fig.axes[1].lines[0].get_color()}
    assert second.get_ylabel() == "Var 1"
    assert [len(ax.lines) for ax in fig.axes] == [2, 1]
    np.testing.assert_array_equal(first.lines[0].get_xdata(), [0, 2])


def test_plot_cluster_means(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
    summary = {"mean": [2, 3], "CI_low": [1, 2], "CI_high": [3, 4], "n": 2}
    fig = plot_cluster_means({0: {0: summary, 12: summary}, 1: {12: summary}})
    assert len(fig.axes) == 2
    # One mean line and one confidence band per cluster; a cluster keeps its color across panels.
    assert [len(ax.lines) for ax in fig.axes] == [2, 1]
    assert [len(ax.collections) for ax in fig.axes] == [2, 1]
    assert fig.axes[0].get_xlabel() == "Timepoint"
    assert fig.axes[1].get_title(loc="left") == "Var 1"
    assert fig.axes[0].lines[1].get_color() == fig.axes[1].lines[0].get_color()
    assert [text.get_text() for text in fig.legends[0].texts] == [
        "Cluster 0 mean (n = 2)",
        "Cluster 12 mean (n = 2)",
        "95% CI",
    ]


def test_plot_attention_draws_ticks_and_keeps_style_local():
    before = plt.rcParams.copy()
    fig = plot_attention([0, 1, 2, 3], np.eye(4), fontscale=1.5)
    heatmap, colorbar = fig.axes
    assert len(heatmap.images) == 1
    assert [tick.get_text() for tick in heatmap.get_xticklabels()] == ["0", "2"]
    assert [tick.get_text() for tick in heatmap.get_yticklabels()] == ["0", "2"]
    assert heatmap.get_xlim() == (0, 4)
    assert heatmap.images[0].colorbar.ax is colorbar
    assert heatmap.images[0].get_cmap().name == "pypots_blue"
    np.testing.assert_array_equal(heatmap.images[0].get_array(), np.eye(4))
    assert plt.rcParams.copy() == before


@pytest.mark.parametrize("function", ["missingness", "clusters", "cluster_means", "attention"])
def test_public_plot_contract(function, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected plt.show()"))
    panels = 2 if function == "missingness" else 1
    fig, axes = plt.subplots(1, panels, squeeze=False)
    before = plt.rcParams.copy()
    plt.figure()
    figures = plt.get_fignums()

    if function == "missingness":
        result = visual.plot_missingness(np.ones((3, 2)), axes=axes)
        assert len(axes[0, 0].collections) == 2
    elif function == "clusters":
        result = visual.plot_clusters({0: {0: [[1, 2, 3]]}}, axes=axes)
        assert len(axes[0, 0].lines) == 1
    elif function == "cluster_means":
        summary = {"mean": [2, 3], "CI_low": [1, 2], "CI_high": [3, 4], "n": 2}
        result = visual.plot_cluster_means({0: {0: summary}}, axes=axes)
        assert len(axes[0, 0].lines) == 1
        assert len(axes[0, 0].collections) == 1
    else:
        result = visual.plot_attention([0, 1], np.eye(2), fontscale=2, ax=axes[0, 0])
        assert len(axes[0, 0].images) == 1

    assert result is fig
    assert plt.get_fignums() == figures
    assert plt.rcParams.copy() == before


def test_plot_rejects_wrong_or_mixed_axes():
    first = plt.figure().add_subplot()
    second = plt.figure().add_subplot()
    with pytest.raises(ValueError, match="2 distinct Axes"):
        plot_missingness(np.ones((3, 2)), axes=first)
    with pytest.raises(ValueError, match="2 distinct Axes"):
        plot_missingness(np.ones((3, 2)), axes=[first, first])
    with pytest.raises(ValueError, match="same figure"):
        plot_missingness(np.ones((3, 2)), axes=[first, second])


def test_plot_data_legacy_style_behavior():
    plt.rcParams["font.size"] = 8
    before = dict(plt.rcParams.copy())
    data = np.ones((1, 2, 1))
    plot_data(data, data, data, sample_idx=0, n_rows=1, n_cols=1)
    fig = plt.gcf()
    fig.canvas.draw()
    # the larger font stays local to the figure, including tick labels created at draw time
    assert dict(plt.rcParams.copy()) == before
    assert {label.get_fontsize() for label in fig.axes[0].get_xticklabels()} == {16}


@pytest.fixture
def missing_dataset():
    return np.array(
        [
            [[np.nan, np.nan], [np.nan, 1], [1, np.nan], [np.nan, 1]],
            [[np.nan, 1], [1, np.nan], [1, np.nan], [1, 1]],
        ]
    )


def test_dataset_missingness_statistics(missing_dataset):
    unchanged = missing_dataset.copy()
    np.testing.assert_array_equal(
        visual.missing_rate_by_time(missing_dataset),
        [[1, 0.5], [0.5, 0.5], [0, 1], [0.5, 0]],
    )
    np.testing.assert_array_equal(visual.gap_length_counts(missing_dataset), [[2, 1, 0, 0], [2, 1, 0, 0]])
    np.testing.assert_array_equal(visual.co_missingness(missing_dataset), [[0.5, 0.125], [0.125, 0.5]])
    np.testing.assert_array_equal(missing_dataset, unchanged)
    np.testing.assert_array_equal(visual.gap_length_counts(np.ones((1, 3, 1))), [[0, 0, 0]])
    np.testing.assert_array_equal(visual.gap_length_counts(np.full((2, 3, 1), np.nan)), [[0, 0, 2]])


@pytest.mark.parametrize(
    ("function", "expected", "xlabel"),
    [
        ("plot_missing_rate", [[1, 0.5, 0, 0.5], [0.5, 0.5, 1, 0]], "Time step"),
        ("plot_co_missingness", [[0.5, 0.125], [0.125, 0.5]], "Feature"),
    ],
)
def test_dataset_missingness_heatmaps(missing_dataset, function, expected, xlabel):
    fig, ax = plt.subplots()
    before = plt.rcParams.copy()
    assert getattr(visual, function)(missing_dataset, ax=ax) is fig
    assert len(fig.axes) == 2
    np.testing.assert_array_equal(ax.images[0].get_array(), expected)
    assert ax.images[0].get_clim() == (0, 1)
    assert ax.get_xlabel() == xlabel
    assert ax.get_ylabel() == "Feature"
    assert plt.rcParams.copy() == before


def test_plot_gap_lengths(missing_dataset):
    fig, axes = plt.subplots(2, 1)
    before = plt.rcParams.copy()
    assert visual.plot_gap_lengths(missing_dataset, axes=axes) is fig
    assert len(fig.axes) == 2
    for index, ax in enumerate(axes):
        assert ax.get_title(loc="left") == f"Feature {index}"
        assert ax.get_xlabel() == "Gap length (steps)"
        assert [bar.get_height() for bar in ax.patches] == [2, 1]
    assert plt.rcParams.copy() == before


def test_plot_anomalies_threshold_and_segments():
    series = np.arange(10).reshape(2, 5, 1)
    scores = [[0, 0, 0, 0, 0], [0.1, 0.7, 0.8, 0.5, 0.9]]
    truth = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1]
    fig, axes = plt.subplots(2, 1)
    before = plt.rcParams.copy()
    assert visual.plot_anomalies(series, scores, 0.5, true_anomalies=truth, sample_idx=1, axes=axes) is fig
    values_ax, score_ax = axes
    np.testing.assert_array_equal(values_ax.lines[0].get_ydata(), [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(score_ax.lines[0].get_ydata(), scores[1])
    np.testing.assert_array_equal(score_ax.lines[1].get_ydata(), [0.5, 0.5])
    assert score_ax.get_ylabel() == "Anomaly score"
    assert score_ax.get_xlabel() == "Time step"
    assert score_ax.get_xlim() == (-0.5, 4.5)
    for ax in axes:
        assert [patch.get_label() for patch in (ax.patches[0], ax.patches[2])] == [
            "True anomaly",
            "Predicted anomaly",
        ]
        spans = [ax.transData.inverted().transform_bbox(patch.get_extents()).intervalx for patch in ax.patches]
        np.testing.assert_allclose(spans, [[-0.5, 1.5], [3.5, 4.5], [0.5, 2.5], [3.5, 4.5]])
    assert plt.rcParams.copy() == before


def test_plot_anomalies_detector_result():
    result = {"anomaly_detection": np.array([0, 1, 0, 0, 1, 1])}
    series = np.arange(6).reshape(2, 3, 1)
    fig = visual.plot_anomalies(series, predicted_anomalies=result, sample_idx=1)
    assert len(fig.axes) == 1
    assert [patch.get_label() for patch in fig.axes[0].patches] == ["Predicted anomaly"]
    with pytest.raises(ValueError, match="scores"):
        visual.plot_anomalies(series, threshold=0.25)
    with pytest.raises(ValueError, match="0 or 1"):
        visual.plot_anomalies(series, predicted_anomalies=[[0, 1, 0], [0, 0, 2]], sample_idx=1)


def test_review_gallery_at_working_scale(review_directory):
    """Render every public plotter on realistic synthetic data for style review."""
    from tests.utils.visual_gallery import realistic_plots

    before = plt.rcParams.copy()
    rendered = set()
    for plot, args, kwargs in realistic_plots():
        fig = plot(*args, **kwargs)
        assert plt.rcParams.copy() == before
        save_review_image(review_directory, f"{plot.__name__}__realistic", fig)
        rendered.add(plot.__name__)
        plt.close(fig)
    required = {name for name in visual.__all__ if name.startswith("plot_")}
    assert required <= rendered, f"Missing realistic review PNGs for: {sorted(required - rendered)}"


@pytest.mark.parametrize("style", ["pypots", None])
def test_review_images_cover_public_plotters(style, review_directory):
    rc = {"figure.dpi": 143, "font.family": "serif"} if style is None else None
    case = "caller_rc" if style is None else "default"
    style_kwargs = {"style": None} if style is None else {}
    with plt.rc_context(rc):
        before = plt.rcParams.copy()
        for plot, args, kwargs in example_plots():
            fig = plot(*args, **kwargs, **style_kwargs)
            assert plt.rcParams.copy() == before
            assert fig.get_dpi() == (110 if style == "pypots" else 143)
            title = fig.axes[0]._left_title if style == "pypots" else fig.axes[0].title
            assert title.get_fontfamily() == (["sans-serif"] if style == "pypots" else ["serif"])
            save_review_image(review_directory, f"{plot.__name__}__{case}", fig)
            plt.close(fig)

        original = np.arange(8, dtype=float).reshape(1, 4, 2)
        observed = original.copy()
        observed[:, 1:3, 0] = np.nan
        plot_data(observed, original, original + 0.5, sample_idx=0, n_rows=1, n_cols=2, fig_size=(9, 3))
        save_review_image(review_directory, f"plot_data__{case}", plt.gcf())

    required = {name for name in visual.__all__ if name.startswith("plot_")} | {"plot_data"}
    rendered = {path.name.split("__")[0] for path in review_directory.glob(f"*__{case}.png")}
    assert required <= rendered, f"Missing review PNGs for: {sorted(required - rendered)}"


@pytest.mark.parametrize("manual_axes", [False, True])
def test_shared_legend_outside_panels(manual_axes, review_directory):
    case = "manual_axes_legend" if manual_axes else "external_legend"
    save_review_image(review_directory, f"plot_forecast__{case}", shared_legend_example(manual_axes))


def test_anomaly_overlap_uses_separate_opaque_bands(review_directory):
    save_review_image(review_directory, "plot_anomalies__overlap", anomaly_overlap_example())


@pytest.mark.parametrize(("plot", "args", "kwargs", "error", "message"), invalid_plot_calls())
def test_plot_validates_inputs(plot, args, kwargs, error, message):
    with pytest.raises(error, match=message):
        plot(*args, **kwargs)


def test_random_sample_selection():
    data = np.arange(12, dtype=float).reshape(3, 4, 1)
    mask = np.array([[[1], [0], [0], [0]], [[0], [1], [0], [0]], [[0], [0], [1], [0]]])
    state = np.random.get_state()
    seed = 23
    expected_idx = np.random.RandomState(seed).randint(0, len(data))
    try:
        np.random.seed(seed)
        plot_data(data, data, data, n_rows=1, n_cols=1, fig_size=(4, 3))
        np.testing.assert_array_equal(plt.gcf().axes[0].lines[0].get_ydata(), data[expected_idx, :, 0])
        np.random.seed(seed)
        result = plot_missingness(mask)
        np.testing.assert_array_equal(result.axes[0].collections[0].get_offsets()[:, 0], [expected_idx])
    finally:
        np.random.set_state(state)


def test_clustering_helpers():
    series = np.arange(16).reshape(4, 2, 2)
    members = visual.clustering.get_cluster_members(series, np.array([4, 1, 4, 1]))
    np.testing.assert_array_equal(members[4], series[[0, 2]])
    np.testing.assert_array_equal(members[1], series[[1, 3]])
    groups = visual.clustering.clusters_for_plotting(members)
    assert groups[4] == {0: [[0, 2], [8, 10]], 1: [[1, 3], [9, 11]]}
    result = visual.clustering.get_cluster_means(groups)[0][4]
    assert result["n"] == 2
    np.testing.assert_array_equal(result["mean"], [4, 6])
    half_width = 4 * np.tan(0.475 * np.pi)
    np.testing.assert_allclose(result["CI_high"], np.array([4, 6]) + half_width)
    np.testing.assert_allclose(result["CI_low"], np.array([4, 6]) - half_width)


def test_cluster_means_interval_with_missing_values():
    series = np.array([[1, 2], [2, np.nan], [4, 6], [7, np.nan], [8, 13]])
    result = visual.clustering.get_cluster_means({0: {0: series.tolist()}})[0][0]

    for step, observed in enumerate([series[:, 0], np.array([2, 6, 13])]):
        low, high = st.t.interval(0.95, len(observed) - 1, loc=observed.mean(), scale=st.sem(observed))
        np.testing.assert_allclose([result["CI_low"][step], result["CI_high"][step]], [low, high])
    assert result["n"] == 5


def test_plot_gap_lengths_without_missingness():
    fig = visual.plot_gap_lengths([1, 2, 3])
    assert [bar.get_height() for bar in fig.axes[0].patches] == [0]


def test_narrow_panel_can_replace_legend():
    fig, ax = plt.subplots(figsize=(2, 2))
    for _ in range(2):
        visual.plot_imputer_comparison([1, np.nan], {"A long imputation method label": [1, 2]}, ax=ax)
    fig.canvas.draw()
    assert len(fig.legends) == 1
    assert fig.legends[0].get_window_extent().y1 < ax.get_tightbbox().y0


@pytest.mark.parametrize("model_case", MODEL_PLOTS)
def test_real_model_output(model_case, review_directory):
    import torch

    n_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2023)
            figures = MODEL_PLOTS[model_case]()
        for name, figure in figures.items():
            assert figure.axes
            save_review_image(review_directory, name, figure)
    finally:
        torch.set_num_threads(n_threads)


@pytest.mark.parametrize("layout", ["tight", "constrained"])
def test_shared_legend_preserves_existing_colorbar_layout(layout):
    fig, (heatmap, comparison) = plt.subplots(1, 2, layout=layout)
    engine = fig.get_layout_engine()
    plot_attention([0, 1], np.eye(2), ax=heatmap)
    visual.plot_imputer_comparison([1, np.nan], {"Method": [1, 2]}, ax=comparison)
    fig.canvas.draw()
    assert fig.get_layout_engine() is engine
    assert fig.legends[0].get_window_extent().y1 < min(ax.get_tightbbox().y0 for ax in fig.axes)
