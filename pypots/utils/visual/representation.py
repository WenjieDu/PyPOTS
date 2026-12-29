"""Plots of learned time-series representations."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ._axes import _figure_legend, _panel_axes
from ._style import CATEGORICAL, _plot_style


def _project_representation(result):
    if isinstance(result, Mapping):
        if "representation" not in result:
            raise ValueError("The prediction dictionary must contain 'representation'.")
        result = result["representation"]
    vectors = np.asarray(result)
    if vectors.ndim == 3:
        raise ValueError("Provide one vector per sample. For TS2Vec, use encoding_window='full_series'.")
    if vectors.ndim != 2 or not vectors.size or vectors.shape[1] < 2:
        raise ValueError("Expected a nonempty array of shape (samples, features) with at least two features.")
    if vectors.dtype.kind not in "iuf" or not np.isfinite(vectors).all():
        raise ValueError("Representations must contain finite real numbers.")
    if vectors.shape[1] == 2:
        return vectors, "Dimension 1", "Dimension 2"
    # Keep the variance ratios finite when squaring large float32 singular values.
    vectors = vectors.astype(float, copy=False)
    if np.all(vectors == vectors[0]):
        raise ValueError("PCA requires at least two distinct sample vectors.")

    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, svd_solver="full")
    points = pca.fit_transform(vectors)
    first, second = pca.explained_variance_ratio_
    return points, f"PC 1 ({first:.1%})", f"PC 2 ({second:.1%})"


def plot_representation(result, *, labels=None, ax: Axes | None = None, style: str | None = "pypots") -> plt.Figure:
    """Plot one point per sample in a two-dimensional representation space.

    Parameters
    ----------
    result :
        A finite array of shape (samples, features) or a prediction dictionary
        containing ``representation``. Two features are drawn directly. For more
        features, fit PCA to all samples together and plot the first two
        components. This requires at least two distinct sample vectors.
    labels :
        Optional one-dimensional array of class labels, one per sample.
        Labels determine the point colors and legend only.
    ax :
        Existing axes for the scatter plot. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The scatter plot with the explained variance of each axis when using PCA.
    """
    points, xlabel, ylabel = _project_representation(result)
    if labels is not None:
        from sklearn.utils.multiclass import unique_labels

        if np.shape(labels) != (len(points),):
            raise ValueError("Provide one class label per sample in a one-dimensional array.")
        classes = unique_labels(labels)
        labels = np.asarray(labels)

    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if style == "pypots":
            ax.margins(x=0.05)
        if labels is None:
            ax.scatter(*points.T, color=CATEGORICAL[0] if style == "pypots" else None, alpha=0.8)
        else:
            # Change the marker when the categorical palette repeats.
            markers = ("o", "s", "^", "D", "v", "P", "X")
            for index, label in enumerate(classes):
                cycle, slot = divmod(index, len(CATEGORICAL))
                ax.scatter(
                    *points[labels == label].T,
                    color=CATEGORICAL[slot] if style == "pypots" else None,
                    marker=markers[cycle % len(markers)],
                    label=f"Class {label}",
                    alpha=0.8,
                )
            _figure_legend(fig)
        return fig
