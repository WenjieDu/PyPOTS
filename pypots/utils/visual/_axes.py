"""Axes handling shared by the visualization functions."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


def _panel_axes(n_rows, n_cols, axes=None, **subplot_kwargs):
    if axes is None:
        fig, grid = plt.subplots(n_rows, n_cols, squeeze=False, **subplot_kwargs)
        return fig, grid.ravel()

    panels = np.asarray(axes, dtype=object).ravel()
    expected = n_rows * n_cols
    if len(panels) != expected or not all(isinstance(ax, Axes) for ax in panels) or len(set(panels)) != expected:
        raise ValueError(f"Provide {expected} distinct Axes.")
    fig = panels[0].get_figure()
    if any(ax.get_figure() is not fig for ax in panels):
        raise ValueError("All axes must belong to the same figure.")
    return fig, panels
