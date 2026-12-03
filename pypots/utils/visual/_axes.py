"""Axes handling shared by the visualization functions."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.layout_engine import ConstrainedLayoutEngine, TightLayoutEngine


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


def _figure_legend(fig, extra_handles=()):
    entries = {}
    for ax in fig.axes:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            entries.setdefault(label, handle)
    for handle in extra_handles:
        entries.setdefault(handle.get_label(), handle)
    for old_legend in tuple(fig.legends):
        if old_legend.get_gid() == "pypots":
            old_legend.remove()

    for n_cols in range(max(1, min(4, len(entries))), 0, -1):
        legend = fig.legend(list(entries.values()), list(entries), loc="lower center", ncol=n_cols)
        box = legend.get_window_extent()
        if box.width <= 0.95 * fig.bbox.width or n_cols == 1:
            break
        legend.remove()
    legend.set_gid("pypots")

    width, height = fig.get_size_inches()
    min_width, min_height = box.width / (fig.dpi * 0.95), box.y1 / (fig.dpi * 0.35)
    if width < min_width or height < min_height:
        fig.set_size_inches(max(width, min_width), max(height, min_height))
    bottom = legend.get_window_extent().y1 / fig.bbox.height + 0.02

    # Manually positioned axes sit outside the layout engine.
    manual = [ax for ax in fig.axes if getattr(ax, "get_subplotspec", lambda: None)() is None]
    if len(manual) < len(fig.axes):
        engine = fig.get_layout_engine()
        if isinstance(engine, TightLayoutEngine):
            engine.set(rect=(0, bottom, 1, 1))
        elif isinstance(engine, ConstrainedLayoutEngine):
            engine.set(rect=(0, bottom, 1, 1 - bottom))
        else:
            fig.set_layout_engine("constrained", rect=(0, bottom, 1, 1 - bottom))
    for ax in manual:
        x, y, width, height = ax.get_position().bounds
        margin = max(0, (ax.bbox.y0 - ax.get_tightbbox().y0) / fig.bbox.height)
        reserved = bottom + margin
        if y < reserved:
            ax.set_position((x, reserved + (1 - reserved) * y, width, (1 - reserved) * height))
