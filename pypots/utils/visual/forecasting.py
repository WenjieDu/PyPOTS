"""Visualization of forecasts and their uncertainty."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np

from ._axes import _figure_legend, _panel_axes
from ._series import _draw_interval, _interval_levels, _quantile_label, _sample_draws, _series_batch
from ._style import FUTURE_WASH, SEMANTIC_COLORS, SURFACE, _line_marker, _marker_ring, _plot_style


def plot_forecast(
    history,
    forecast=None,
    ground_truth=None,
    *,
    quantiles: Mapping[float, np.ndarray] | None = None,
    interval: tuple[float, float] = (0.1, 0.9),
    sample_idx=0,
    axes=None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot forecast context, predictions, ground truth, and optional uncertainty.

    Parameters
    ----------
    history :
        Historical values with shape (samples, steps, features). A single
        series may omit the sample axis, or both the sample and feature axes.
    forecast :
        Point forecasts shaped like history with forecast steps in place of
        historical steps, or draws of shape (samples, draws, forecast steps,
        features). Accepts a PyPOTS predict() dictionary with ``forecasting``
        and optional ``forecasting_samples`` keys.
    ground_truth :
        Optional held-out observations matching the point forecast shape.
    quantiles :
        Optional forecasts keyed by quantile probability, in the point forecast
        shape. The lowest and highest probabilities define a band. A supplied
        0.5 quantile acts as the forecast when the point estimate is omitted.
    interval :
        Lower and upper probabilities used to summarize draws. The line is
        the supplied point estimate or the sample median.
    sample_idx :
        Index or sequence of indices of samples to draw. Each sample occupies
        a row, with one column per feature. All arrays share the sample and
        feature order.
    axes :
        Existing axes in row-major order. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The forecast panels. Step zero is the first forecast step.
    """
    history = _series_batch(history, "history")
    draws = None
    if isinstance(forecast, Mapping):
        draws = forecast.get("forecasting_samples")
        forecast = forecast["forecasting"]
    if forecast is not None and np.ndim(forecast) == 4:
        if draws is not None:
            raise ValueError("Provide forecast draws in only one input.")
        draws, forecast = forecast, None

    point = None if forecast is None else _series_batch(forecast, "forecast")
    if draws is not None:
        draws = _sample_draws(draws)
    if quantiles is not None:
        if draws is not None:
            raise ValueError("Provide either explicit quantiles or forecast draws.")
        if len(quantiles) < 2 or not all(0 <= level <= 1 for level in quantiles):
            raise ValueError("quantiles must specify at least two probabilities between 0 and 1.")
        quantiles = {level: _series_batch(values, "quantiles") for level, values in quantiles.items()}
        low, high = min(quantiles), max(quantiles)
        if point is None:
            point = quantiles.get(0.5)
        shape = quantiles[low].shape
        if any(values.shape != shape for values in quantiles.values()):
            raise ValueError("All quantiles must share the same shape.")
    elif draws is not None:
        shape = (draws.shape[0], *draws.shape[2:])
        levels = _interval_levels(interval)
        low, _, high = levels
    elif point is not None:
        shape = point.shape
    else:
        raise ValueError("Provide a forecast or quantiles.")

    n_samples, n_steps, n_features = shape
    if (n_samples, n_features) != (history.shape[0], history.shape[2]):
        raise ValueError("history and forecast must share the sample and feature dimensions.")
    if point is not None and point.shape != shape:
        raise ValueError("The point forecast must match the shape of the uncertainty forecast.")
    if ground_truth is not None:
        ground_truth = _series_batch(ground_truth, "ground_truth")
        if ground_truth.shape != shape:
            raise ValueError("ground_truth must match the forecast shape.")

    samples = np.atleast_1d(sample_idx)
    if (
        samples.ndim != 1
        or not samples.size
        or not np.issubdtype(samples.dtype, np.integer)
        or np.any((samples < 0) | (samples >= n_samples))
    ):
        raise ValueError("sample_idx must contain valid sample indices.")

    with _plot_style(style):
        fig, panels = _panel_axes(
            len(samples), n_features, axes, figsize=(4 * n_features, 3 * len(samples)), layout="constrained"
        )
        context_steps = np.arange(-history.shape[1], 0)
        forecast_steps = np.arange(n_steps)
        # Future lines start at the last history step so the forecast reads as its continuation.
        joined_steps = np.concatenate(([context_steps[-1]], forecast_steps))
        history_marker = _line_marker(len(context_steps))
        future_marker = _line_marker(n_steps)
        ring = _marker_ring(style)
        for row, sample in zip(panels.reshape(len(samples), n_features), samples):
            for feature, ax in enumerate(row):
                last_seen = history[sample, -1, feature]
                if style == "pypots":
                    ax.axvspan(-0.5, n_steps - 0.5, color=FUTURE_WASH, linewidth=0, zorder=0)
                ax.plot(
                    context_steps,
                    history[sample, :, feature],
                    color=SEMANTIC_COLORS["observed"],
                    marker=history_marker,
                    label="History",
                    **ring,
                )
                estimate = None if point is None else point[sample, :, feature]
                if draws is not None:
                    lower, median, upper = np.quantile(draws[sample, :, :, feature], levels, axis=0)
                    _draw_interval(ax, forecast_steps, lower, upper, f"{_quantile_label(low, high)} sample quantiles")
                    if estimate is None:
                        estimate = median
                elif quantiles is not None:
                    _draw_interval(
                        ax,
                        forecast_steps,
                        quantiles[low][sample, :, feature],
                        quantiles[high][sample, :, feature],
                        f"{_quantile_label(low, high)} quantiles",
                    )
                if estimate is not None:
                    ax.plot(
                        joined_steps,
                        np.concatenate(([last_seen], estimate)),
                        color=SEMANTIC_COLORS["forecast"],
                        marker=future_marker,
                        markevery=slice(1, None),
                        label="Forecast",
                        zorder=3,
                        **ring,
                    )
                if ground_truth is not None:
                    ax.plot(
                        joined_steps,
                        np.concatenate(([last_seen], ground_truth[sample, :, feature])),
                        "--",
                        color=SEMANTIC_COLORS["ground_truth"],
                        marker=future_marker,
                        markevery=slice(1, None),
                        markerfacecolor=SURFACE,
                        label="Ground truth",
                    )
                ax.set(title=f"Sample {sample} · Feature {feature}", xlabel="Time step", ylabel="Value")
        _figure_legend(fig)
        return fig
