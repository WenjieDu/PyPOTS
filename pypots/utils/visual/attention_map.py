"""
Utilities for attention map visualization.
"""

# Created by Anshuman Swain <aswai@seas.upenn.edu> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import ArrayLike

from ._axes import _panel_axes


def plot_attention(
    timeSteps: ArrayLike, attention: np.ndarray, fontscale: float | None = None, *, ax: Axes | None = None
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

    Returns
    -------
    Figure
        The attention heatmap and its colorbar.
    """

    import seaborn as sns

    assert attention.ndim == 2, "The attention matrix is not two-dimensional"
    labels = [str(step) for step in timeSteps]
    fig, (ax,) = _panel_axes(1, 1, ax)
    sns.heatmap(attention, ax=ax, xticklabels=labels, yticklabels=labels, linewidths=0, cbar=True)
    ax.set_xticks(ax.get_xticks()[::2], labels=labels[::2])
    ax.set_yticks(ax.get_yticks()[::2], labels=labels[::2])
    label_size = 10 if fontscale is None else 10 * fontscale
    ax.tick_params(left=True, bottom=True, labelsize=label_size)
    ax.collections[-1].colorbar.ax.tick_params(labelsize=label_size)

    return fig
