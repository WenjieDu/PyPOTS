"""Plots of the training process of neural-network models."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from ._axes import _figure_legend, _panel_axes
from ._style import CATEGORICAL, INK_MUTED, _line_marker, _marker_ring, _plot_style

_CURVES = (
    ("training_loss", "training_loss_name", "Training", CATEGORICAL[0]),
    ("validation_metric", "validation_metric_name", "Validation", CATEGORICAL[1]),
)


def _training_curves(history):
    if not isinstance(history, Mapping):
        history = getattr(history, "training_history", None)
        if history is None:
            raise ValueError("Provide a model trained in this session or its training_history dictionary.")
    epochs = np.asarray(history["epoch"])
    curves = []
    for key, name, label, color in _CURVES:
        values = np.asarray(history[key], dtype=float)
        if len(values) != len(epochs):
            raise ValueError(f"The history must contain one '{key}' value for each epoch.")
        if np.isfinite(values).any():
            curves.append((history[name], label, color, values))
    if not curves:
        raise ValueError("The training history contains no finite values.")
    return epochs, curves, history["best_epoch"]


def plot_training_curves(history, *, axes=None, style: str | None = "pypots") -> plt.Figure:
    """Plot the training loss and the validation metric of each epoch.

    Parameters
    ----------
    history :
        A neural-network model trained in this session or its
        ``training_history`` dictionary. Missing values leave gaps.
    axes :
        Existing axes for the panels. If omitted, create a figure. Provide one
        axes if there is no validation metric or if it has the same name as the
        training loss, and otherwise two axes for training and validation.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        One curve for training and one for validation. A dashed line marks the
        epoch of the selected model.
    """
    epochs, curves, best_epoch = _training_curves(history)
    names = list(dict.fromkeys(name for name, *_ in curves))
    with _plot_style(style):
        fig, axes = _panel_axes(len(names), 1, axes, figsize=(7, 2.7 * len(names)), sharex=True, layout="constrained")
        panels = dict(zip(names, axes))
        for name, label, color, values in curves:
            panels[name].plot(
                epochs, values, color=color, marker=_line_marker(len(epochs)), label=label, **_marker_ring(style)
            )
        for name, ax in panels.items():
            if best_epoch is not None:
                ax.axvline(best_epoch, color=INK_MUTED, linestyle="--", linewidth=1.1, zorder=1, label="Best epoch")
            ax.set_ylabel(name)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        axes[-1].set_xlabel("Epoch")
        _figure_legend(fig)
        return fig
