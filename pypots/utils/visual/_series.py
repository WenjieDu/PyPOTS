"""Shape and interval handling for time-series plots."""

# License: BSD-3-Clause

import numpy as np

from ._style import SEMANTIC_COLORS, UNCERTAINTY_ALPHA


def _series_batch(values, name):
    series = np.asarray(values)
    if series.ndim == 1:
        series = series[None, :, None]
    elif series.ndim == 2:
        series = series[None, ...]
    if series.ndim != 3 or not series.size:
        raise ValueError(f"{name} must have nonempty shape (steps,), (steps, features), or (samples, steps, features).")
    return series


def _sample_draws(values):
    draws = np.asarray(values)
    if draws.ndim != 4 or not draws.size:
        raise ValueError("Draws must have nonempty shape (samples, draws, steps, features).")
    return draws


def _interval_levels(interval):
    lower, upper = interval
    if not 0 <= lower < upper <= 1:
        raise ValueError("interval must contain two increasing probabilities between 0 and 1.")
    return lower, 0.5, upper


def _quantile_label(lower, upper):
    return f"{100 * lower:g}%–{100 * upper:g}%"


def _draw_interval(ax, steps, lower, upper, label):
    color = SEMANTIC_COLORS["uncertainty"]
    if len(steps) == 1:
        ax.vlines(steps, lower, upper, alpha=0.5, color=color, linewidth=6, label=label)
    else:
        ax.fill_between(steps, lower, upper, alpha=UNCERTAINTY_ALPHA, color=color, linewidth=0, label=label)


def _run_bounds(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges[::2], edges[1::2]
