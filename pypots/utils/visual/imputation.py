"""Visualization of imputation uncertainty, errors, and comparisons."""

# License: BSD-3-Clause

from collections.abc import Mapping
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from ._axes import _figure_legend, _panel_axes
from ._series import _draw_interval, _interval_levels, _quantile_label, _run_bounds, _sample_draws, _series_batch
from ._style import SEMANTIC_COLORS, _plot_style


def _matching_series(values, name, shape):
    series = _series_batch(values, name)
    if series.shape != shape:
        raise ValueError(f"{name} must match the input series shape {shape}.")
    return series


def _plot_observed(ax, steps, observed):
    present = ~np.isnan(observed)
    ax.plot(steps[present], observed[present], "o", color=SEMANTIC_COLORS["observed"], label="Observed")


def plot_imputation_uncertainty(
    observed,
    imputation,
    *,
    interval: tuple[float, float] = (0.1, 0.9),
    sample_idx: int = 0,
    feature_idx: int = 0,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot observed values and the uncertainty of sampled imputations.

    Parameters
    ----------
    observed :
        Series with shape (samples, steps, features) and NaN for missing
        values. For a single series, the sample axis or both the sample and
        feature axes may be omitted.
    imputation :
        Array with shape (samples, draws, steps, features), or a PyPOTS
        predict() result. CSDI and GP-VAE return draws under ``imputation``.
        LIFT-S returns its point estimate under ``imputation`` and draws
        under ``imputation_samples``.
    interval :
        Lower and upper sample quantiles. The line is the point estimate if
        supplied and the sample median otherwise.
    sample_idx :
        Sample to plot.
    feature_idx :
        Feature to plot.
    ax :
        Existing axes for the series. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The imputation with a sample quantile band and observed markers.
    """
    observed = _series_batch(observed, "observed")
    point = None
    if isinstance(imputation, Mapping):
        if "imputation_samples" in imputation:
            point = _matching_series(imputation["imputation"], "imputation", observed.shape)
            imputation = imputation["imputation_samples"]
        else:
            imputation = imputation["imputation"]
    draws = _sample_draws(imputation)
    if (draws.shape[0], *draws.shape[2:]) != observed.shape:
        raise ValueError("imputation draws must match the observed sample, step, and feature dimensions.")
    levels = _interval_levels(interval)
    lower, median, upper = np.quantile(draws[sample_idx, :, :, feature_idx], levels, axis=0)
    estimate = median if point is None else point[sample_idx, :, feature_idx]
    series = observed[sample_idx, :, feature_idx]

    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        steps = np.arange(len(series))
        _draw_interval(ax, steps, lower, upper, f"{_quantile_label(*interval)} sample quantiles")
        ax.plot(steps, estimate, ".-", color=SEMANTIC_COLORS["imputed"], label="Imputed")
        _plot_observed(ax, steps, series)
        ax.set(xlabel="Time step", ylabel="Value")
        _figure_legend(fig)
        return fig


def plot_imputation_error_by_gap(
    ground_truth, imputed, indicating_mask, *, ax: Axes | None = None, style: str | None = "pypots"
) -> plt.Figure:
    """Plot pointwise mean absolute error by artificial gap length.

    Parameters
    ----------
    ground_truth :
        Reference values with shape (samples, steps, features). A single
        series may omit the sample axis or both the sample and feature axes.
    imputed :
        Imputed point estimates matching ground_truth.
    indicating_mask :
        Boolean or binary mask matching ground_truth, with 1 for artificially
        masked values to evaluate. A gap is a consecutive run of ones in one
        sample and feature. Indicated reference and imputed values must be
        finite. Other values do not contribute to the error.
    ax :
        Existing axes for the MAE bars. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        One MAE bar per observed artificial gap length.
    """
    ground_truth = _series_batch(ground_truth, "ground_truth").astype(float, copy=False)
    imputed = _matching_series(imputed, "imputed", ground_truth.shape).astype(float, copy=False)
    mask = _matching_series(indicating_mask, "indicating_mask", ground_truth.shape)
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("indicating_mask must contain only 0 or 1.")
    mask = mask.astype(bool, copy=False)
    if not (np.isfinite(ground_truth[mask]).all() and np.isfinite(imputed[mask]).all()):
        raise ValueError("ground_truth and imputed must be finite where indicating_mask is 1.")

    n_steps = ground_truth.shape[1]
    error_sums = np.zeros(n_steps + 1)
    point_counts = np.zeros(n_steps + 1, dtype=int)
    for sample, sample_mask in enumerate(mask):
        for feature, series_mask in enumerate(sample_mask.T):
            starts, stops = _run_bounds(series_mask)
            for start, stop in zip(starts, stops):
                length = stop - start
                delta = ground_truth[sample, start:stop, feature] - imputed[sample, start:stop, feature]
                error_sums[length] += np.abs(delta).sum()
                point_counts[length] += length

    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        lengths = np.flatnonzero(point_counts)
        ax.bar(lengths, error_sums[lengths] / point_counts[lengths])
        ax.set(xlabel="Gap length (steps)", ylabel="MAE")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return fig


def plot_imputer_comparison(
    observed,
    imputations: Mapping[str, np.ndarray],
    *,
    ground_truth=None,
    sample_idx: int = 0,
    feature_idx: int = 0,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Overlay imputed point estimates for one series.

    Parameters
    ----------
    observed :
        Series with shape (samples, steps, features) and NaN for missing
        values. For a single series, the sample axis or both the sample and
        feature axes may be omitted.
    imputations :
        Mapping of method names to imputed arrays matching observed.
    ground_truth :
        Optional reference values matching observed.
    sample_idx :
        Sample to plot.
    feature_idx :
        Feature to plot.
    ax :
        Existing axes for the comparison. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The imputed series with observed markers and optional ground truth.
    """
    if not imputations:
        raise ValueError("Provide at least one imputation.")
    observed = _series_batch(observed, "observed")
    series = observed[sample_idx, :, feature_idx]
    estimates = {
        name: _matching_series(values, name, observed.shape)[sample_idx, :, feature_idx]
        for name, values in imputations.items()
    }
    if ground_truth is not None:
        ground_truth = _matching_series(ground_truth, "ground_truth", observed.shape)[sample_idx, :, feature_idx]

    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        steps = np.arange(len(series))
        for (name, estimate), line_format in zip(estimates.items(), cycle((".-", "o--", "s-.", "^:"))):
            ax.plot(steps, estimate, line_format, color=SEMANTIC_COLORS["imputed"], label=name)
        if ground_truth is not None:
            ax.plot(steps, ground_truth, "--", color=SEMANTIC_COLORS["ground_truth"], label="Ground truth")
        _plot_observed(ax, steps, series)
        ax.set(xlabel="Time step", ylabel="Value")
        _figure_legend(fig)
        return fig
