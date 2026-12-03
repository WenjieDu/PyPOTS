"""Dataset-level missingness statistics and plots."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from ._axes import _panel_axes
from ._series import _run_bounds, _series_batch
from ._style import RATE_COLORMAP, _plot_style


def missing_rate_by_time(X) -> np.ndarray:
    """Compute the fraction of samples missing at each step and feature.

    Parameters
    ----------
    X :
        Time series of shape (samples, steps, features) with NaN for missing
        values. A single sample may omit the sample axis.

    Returns
    -------
    ndarray
        Missing fractions with shape (steps, features).
    """
    return np.isnan(_series_batch(X, "X")).mean(axis=0)


def gap_length_counts(X) -> np.ndarray:
    """Count runs of consecutive missing steps for each feature.

    Parameters
    ----------
    X :
        Time series of shape (samples, steps, features) with NaN for missing
        values. A single sample may omit the sample axis.

    Returns
    -------
    ndarray
        Integer array of shape (features, steps). Column i counts runs of
        length i + 1. Runs stay within individual samples.
    """
    mask = np.isnan(_series_batch(X, "X"))
    n_steps, n_features = mask.shape[1:]
    counts = np.zeros((n_features, n_steps), dtype=int)
    for sample in mask:
        for feature, observed_gaps in enumerate(sample.T):
            starts, stops = _run_bounds(observed_gaps)
            counts[feature] += np.bincount(stops - starts, minlength=n_steps + 1)[1:]
    return counts


def co_missingness(X) -> np.ndarray:
    """Calculate the joint missing fraction for every pair of features.

    Parameters
    ----------
    X :
        Time series of shape (samples, steps, features) with NaN for missing
        values. A single sample may omit the sample axis.

    Returns
    -------
    ndarray
        Square array of shape (features, features). Entry (i, j) is the
        fraction of all sample-step pairs where both features are missing.
        The diagonal gives each feature's overall missing rate.
    """
    data = _series_batch(X, "X")
    mask = np.isnan(data).reshape(-1, data.shape[-1]).astype(float)
    return (mask.T @ mask) / len(mask)


def plot_missing_rate(X, *, ax: Axes | None = None, style: str | None = "pypots") -> plt.Figure:
    """Show the missing fraction by time step and feature as a heatmap.

    Parameters
    ----------
    X :
        Time series accepted by missing_rate_by_time.
    ax :
        Existing axes for the heatmap. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The heatmap figure with a missing-rate colorbar.
    """
    rate = missing_rate_by_time(X)
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        image = ax.imshow(rate.T, aspect="auto", interpolation="nearest", cmap=RATE_COLORMAP, vmin=0, vmax=1)
        ax.grid(False)
        ax.set(xlabel="Time step", ylabel="Feature")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        fig.colorbar(image, ax=ax, label="Missing fraction").ax.grid(False)
        return fig


def plot_gap_lengths(X, *, axes=None, style: str | None = "pypots") -> plt.Figure:
    """Show the distribution of consecutive missing runs per feature.

    Parameters
    ----------
    X :
        Time series accepted by gap_length_counts.
    axes :
        One existing axes per feature in feature order. If omitted, create a
        figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The gap-length counts with one panel per feature.
    """
    counts = gap_length_counts(X)
    n_features = len(counts)
    with _plot_style(style):
        fig, axes = _panel_axes(n_features, 1, axes, figsize=(7, 2.4 * n_features), layout="constrained")
        lengths = np.flatnonzero(counts.any(axis=0)) + 1
        if not len(lengths):
            lengths = np.array([1])
        for feature, ax in enumerate(axes):
            ax.bar(lengths, counts[feature, lengths - 1])
            ax.set(title=f"Feature {feature}", xlabel="Gap length (steps)", ylabel="Count")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        return fig


def plot_co_missingness(X, *, ax: Axes | None = None, style: str | None = "pypots") -> plt.Figure:
    """Show the joint missing fraction of each feature pair as a heatmap.

    Parameters
    ----------
    X :
        Time series accepted by co_missingness.
    ax :
        Existing axes for the heatmap. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The co-missingness heatmap with a joint missing fraction colorbar.
    """
    rates = co_missingness(X)
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        image = ax.imshow(rates, interpolation="nearest", cmap=RATE_COLORMAP, vmin=0, vmax=1)
        ax.grid(False)
        ax.set(xlabel="Feature", ylabel="Feature")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        fig.colorbar(image, ax=ax, label="Joint missing fraction").ax.grid(False)
        return fig
