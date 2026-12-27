"""Classification plots for time series."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from ._axes import _panel_axes
from ._style import INK, SURFACE, _colormap, _plot_style, _style_colorbar, _style_heatmap_axes


def plot_confusion_matrix(
    y_true,
    y_pred,
    *,
    labels=None,
    normalize: str | None = None,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot true classes by row and predicted classes by column.

    Parameters
    ----------
    y_true :
        One true class label per sample.
    y_pred :
        Predicted labels or a PyPOTS ``predict()`` dictionary containing ``classification``.
    labels :
        Class order for both axes. Include each observed class once. Extra
        classes are allowed. By default, use the sorted union of both inputs.
    normalize :
        Show counts by default. Use ``"true"`` for row fractions, ``"pred"``
        for column fractions or ``"all"`` for fractions of all samples.
    ax :
        Existing axes for the heatmap. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The confusion matrix and its colorbar.
    """
    from sklearn.metrics import confusion_matrix
    from sklearn.utils.multiclass import unique_labels

    if isinstance(y_pred, Mapping):
        if "classification" not in y_pred:
            raise ValueError("The prediction dictionary must contain 'classification' labels.")
        y_pred = y_pred["classification"]

    observed = unique_labels(y_true, y_pred)
    if not observed.size:
        raise ValueError("Provide at least one pair of class labels.")
    if labels is None:
        labels = observed
    else:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(set(labels)) != len(labels) or not set(observed).issubset(labels):
            raise ValueError("labels must contain each observed class once and have no duplicates.")

    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        image = ax.imshow(
            matrix,
            interpolation="nearest",
            origin="upper",
            cmap=_colormap(style),
            vmin=0,
            vmax=1 if normalize else None,
        )
        _style_heatmap_axes(ax, style)
        ax.set_xticks(np.arange(len(labels)), labels=labels)
        ax.set_yticks(np.arange(len(labels)), labels=labels)
        ax.set(xlabel="Predicted label", ylabel="True label")
        unit = {
            None: "Count",
            "true": "Fraction of true class",
            "pred": "Fraction of predicted class",
            "all": "Fraction",
        }
        colorbar = fig.colorbar(image, ax=ax, label=unit[normalize], shrink=0.9, aspect=30)
        if normalize is None:
            colorbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        _style_colorbar(colorbar, style)
        if style == "pypots" and len(labels) <= 12:
            for (row, col), value in np.ndenumerate(matrix):
                color = SURFACE if image.norm(value) > 0.55 else INK
                ax.text(col, row, f"{value:.2f}" if normalize else str(value), ha="center", va="center", color=color)
        return fig
