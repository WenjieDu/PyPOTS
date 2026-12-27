"""Visualization of scores and segments for anomaly detection."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np

from ._axes import _figure_legend, _panel_axes
from ._series import _run_bounds, _series_batch
from ._style import SEMANTIC_COLORS, _line_marker, _marker_ring, _plot_style


def _time_vector(values, name, sample_shape, sample_idx):
    if values is None:
        return None
    values = np.asarray(values)
    n_samples, n_steps = sample_shape
    if values.shape == (n_steps,):
        return values
    if values.shape in (sample_shape, (n_samples * n_steps,), (*sample_shape, 1)):
        return values.reshape(sample_shape)[sample_idx]
    raise ValueError(f"{name} must contain one value per time step for the selected sample or the whole batch.")


def plot_anomalies(
    series,
    scores=None,
    threshold: float | None = None,
    *,
    true_anomalies=None,
    predicted_anomalies=None,
    sample_idx: int = 0,
    feature_idx: int = 0,
    axes=None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot a series, optional anomaly scores, and shaded anomaly segments.

    Parameters
    ----------
    series :
        Values with shape (samples, steps, features). A single series may
        omit the sample axis or both the sample and feature axes.
    scores :
        Optional anomaly scores with one value per step. Scores and labels
        may be for the selected sample or the full batch. Batch values may
        be two-dimensional, have a trailing singleton axis, or be flattened
        in sample order.
    threshold :
        Optional score threshold. If no predicted labels are provided, steps
        with scores strictly above this threshold are shaded as predictions.
    true_anomalies :
        Optional binary labels for the true anomalies.
    predicted_anomalies :
        Optional binary labels or a PyPOTS predict() dictionary containing
        ``anomaly_detection``. PyPOTS detectors ordinarily return flattened
        labels. Supply scores and threshold separately when available.
    sample_idx :
        Sample to plot.
    feature_idx :
        Feature to plot.
    axes :
        Existing axes, in series then score order. Supply one axes if
        scores are omitted and two otherwise. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The series and optional score panels, with contiguous anomaly
        runs shaded.
    """
    series = _series_batch(series, "series")
    trace = series[sample_idx, :, feature_idx]
    sample_shape = series.shape[:2]
    scores = _time_vector(scores, "scores", sample_shape, sample_idx)
    if threshold is not None:
        if scores is None:
            raise ValueError("Provide scores when plotting a threshold.")
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite.")
    if isinstance(predicted_anomalies, Mapping):
        predicted_anomalies = predicted_anomalies["anomaly_detection"]
    truth = _time_vector(true_anomalies, "true_anomalies", sample_shape, sample_idx)
    predicted = _time_vector(predicted_anomalies, "predicted_anomalies", sample_shape, sample_idx)
    if predicted is None and threshold is not None:
        predicted = scores > threshold

    segments = []
    for values, name, color, band in (
        # Truth shades the whole panel; predictions are an opaque strip along the baseline, so overlaps stay legible.
        (truth, "True anomaly", SEMANTIC_COLORS["true_anomaly"], (0, 1, 0.14)),
        (predicted, "Predicted anomaly", SEMANTIC_COLORS["predicted_anomaly"], (0, 0.05, 1)),
    ):
        if values is not None:
            if not np.all((values == 0) | (values == 1)):
                raise ValueError(f"{name} labels must contain only 0 or 1.")
            starts, stops = _run_bounds(values.astype(bool, copy=False))
            segments.extend(
                (start - 0.5, stop - 0.5, color, band, name if i == 0 else None)
                for i, (start, stop) in enumerate(zip(starts, stops))
            )

    n_rows = 1 if scores is None else 2
    with _plot_style(style):
        fig, axes = _panel_axes(n_rows, 1, axes, figsize=(9, 2.7 * n_rows), sharex=True, layout="constrained")
        steps = np.arange(len(trace))
        marker = _line_marker(len(trace))
        ring = _marker_ring(style)
        axes[0].plot(steps, trace, color=SEMANTIC_COLORS["observed"], marker=marker, label="Series", zorder=3, **ring)
        axes[0].set_ylabel("Value")
        if scores is not None:
            axes[1].plot(
                steps,
                scores,
                color=SEMANTIC_COLORS["anomaly_score"],
                marker=marker,
                label="Anomaly score",
                zorder=3,
                **ring,
            )
            if threshold is not None:
                axes[1].axhline(
                    threshold, color=SEMANTIC_COLORS["threshold"], linestyle="--", linewidth=1.1, label="Threshold"
                )
            axes[1].set_ylabel("Anomaly score")

        for ax in axes:
            for start, stop, color, band, label in segments:
                ax.axvspan(
                    start, stop, ymin=band[0], ymax=band[1], color=color, alpha=band[2], linewidth=0, label=label
                )
            ax.set_xlim(-0.5, len(trace) - 0.5)
        axes[-1].set_xlabel("Time step")
        _figure_legend(fig)
        return fig
