"""
Utilities for attention map visualization.
"""

# Created by Anshuman Swain <aswai@seas.upenn.edu> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from numpy.typing import ArrayLike

from ._axes import _panel_axes
from ._style import _colormap, _plot_style, _style_colorbar, _style_heatmap_axes


def plot_attention(
    timeSteps: ArrayLike,
    attention: np.ndarray,
    fontscale: float | None = None,
    *,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Visualize the map of attention weights from Transformer-based models.

    Parameters
    ----------
    timeSteps :
        Tick labels for the input time steps. Values are converted to strings.

    attention :
        Two-dimensional matrix of attention weights.

    fontscale :
        Scale factor for heatmap and colorbar tick labels.

    ax :
        Existing Matplotlib axes for the heatmap. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The attention heatmap and its colorbar.
    """

    attention = np.asarray(attention)
    assert attention.ndim == 2, "The attention matrix is not two-dimensional"
    rows, cols = attention.shape
    labels = [str(step) for step in timeSteps]
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        image = ax.imshow(
            attention,
            extent=(0, cols, rows, 0),
            origin="upper",
            aspect="auto",
            cmap=_colormap(style),
            interpolation="nearest",
        )
        _style_heatmap_axes(ax, style)
        # Every other label on short sequences; about a dozen on long ones so labels never collide.
        x_step, y_step = (max(2, -(-length // 12)) for length in (cols, rows))
        ax.set_xticks(np.arange(0, min(cols, len(labels)), x_step) + 0.5, labels=labels[:cols:x_step])
        ax.set_yticks(np.arange(0, min(rows, len(labels)), y_step) + 0.5, labels=labels[:rows:y_step])
        colorbar = fig.colorbar(image, ax=ax, shrink=0.9, aspect=30)
        _style_colorbar(colorbar, style)
        ax.set(xlabel="Key time step", ylabel="Query time step")
        if fontscale is not None:
            for axis in ("x", "y"):
                label_size = FontProperties(size=plt.rcParams[f"{axis}tick.labelsize"]).get_size_in_points()
                ax.tick_params(axis=axis, labelsize=label_size * fontscale)
            colorbar.ax.tick_params(labelsize=label_size * fontscale)

        return fig
