"""Plots of learned time-series representations."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.markers import MarkerStyle

from ._axes import _figure_legend, _panel_axes
from ._style import CATEGORICAL, SURFACE, _marker_ring, _plot_style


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
        Labels control the markers and legend without affecting the projection.
    ax :
        Existing axes for the scatter plot. If omitted, create axes with equal
        scaling along both dimensions.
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

    create_axes = ax is None
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if create_axes:
            ax.set_aspect("equal", adjustable="datalim")
        size = np.clip(600 / np.sqrt(len(points)), 5, 25)
        scatter = {"s": size, "alpha": 0.8 if size >= 16 else 0.55}
        if style == "pypots":
            if create_axes:
                ax.margins(x=0.05)
                ax.grid(True, axis="both")
            if size >= 16:
                scatter.update(edgecolors=SURFACE, linewidths=0.5)
        if labels is None:
            ax.scatter(*points.T, color=CATEGORICAL[0] if style == "pypots" else None, **scatter)
        else:
            # Shuffle once across classes so no class is consistently drawn on top.
            order = np.random.default_rng(0).permutation(len(points))
            indices = np.searchsorted(classes, labels[order])
            palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["black"])
            dots = ax.scatter(*points[order].T, color=[palette[i % len(palette)] for i in indices], **scatter)

            # Keep classes distinguishable when the palette repeats.
            markers = ("o", "s", "^", "D", "v", "P", "X")
            if len(classes) > len(palette):
                styles = [MarkerStyle(marker) for marker in markers]
                paths = [m.get_path().transformed(m.get_transform()) for m in styles]
                dots.set_paths([paths[i // len(palette) % len(paths)] for i in indices])
            for index, label in enumerate(classes):
                cycle, slot = divmod(index, len(palette))
                ax.plot(
                    [],
                    [],
                    linestyle="none",
                    color=palette[slot],
                    marker=markers[cycle % len(markers)],
                    label=f"Class {label}",
                    **_marker_ring(style),
                )
            _figure_legend(fig)
        return fig
