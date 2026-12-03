"""Shared styling and semantic colors for the plotting utilities.

The palette follows one rule: real data is drawn in ink, model output in blue, and
uncertainty as a wash of the estimate's own hue. Categorical slots are a fixed,
color-vision-checked order and are never cycled past the eighth series.
"""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
from matplotlib import cycler, font_manager
from matplotlib.colors import LinearSegmentedColormap

# Fixed categorical order; adjacent pairs stay distinguishable under the common color-vision deficiencies.
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

INK = "#2b2a28"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e6e5df"
BASELINE = "#c3c2b7"
SURFACE = "#ffffff"

SEMANTIC_COLORS = {
    "observed": INK,
    "ground_truth": INK,
    "imputed": CATEGORICAL[0],
    "forecast": CATEGORICAL[0],
    "uncertainty": CATEGORICAL[0],
    "true_anomaly": "#e34948",
    "predicted_anomaly": "#eda100",
    "anomaly_score": CATEGORICAL[0],
    "threshold": INK_MUTED,
    "bar": CATEGORICAL[0],
}
UNCERTAINTY_ALPHA = 0.16
# A faint wash marks the forecast horizon behind the data.
FUTURE_WASH = "#f4f3ef"

# One-hue sequential ramp (light to dark blue); low values recede toward the surface.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "pypots_blue", ("#f5f9fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b")
)
HEATMAP_COLORMAP = SEQUENTIAL
RATE_COLORMAP = SEQUENTIAL

_FONT_STACK = ("Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")


def _available_fonts():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    # Listing only installed families avoids a findfont warning for every missing one.
    return [name for name in _FONT_STACK if name in installed] or ["DejaVu Sans"]


PYPOTS_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": _available_fonts(),
    "font.size": 9.5,
    "text.color": INK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.titlepad": 8,
    "axes.labelsize": 9,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelpad": 5,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=CATEGORICAL),
    "axes.xmargin": 0.01,
    "axes.ymargin": 0.08,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "xtick.color": BASELINE,
    "xtick.labelcolor": INK_MUTED,
    "xtick.labelsize": 8.5,
    "xtick.major.size": 3,
    "xtick.major.width": 0.8,
    "xtick.major.pad": 4,
    "ytick.color": BASELINE,
    "ytick.labelcolor": INK_MUTED,
    "ytick.labelsize": 8.5,
    "ytick.major.size": 0,
    "ytick.major.pad": 4,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "lines.markeredgewidth": 0.8,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round",
    "patch.linewidth": 0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": INK_SECONDARY,
    "legend.handlelength": 1.6,
    "legend.handleheight": 0.8,
    "legend.columnspacing": 1.8,
    "legend.borderaxespad": 0.2,
    "image.interpolation": "nearest",
    "figure.facecolor": SURFACE,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.facecolor": SURFACE,
}

# Point markers stay readable on short series and become clutter on long ones.
MARKER_MAX_STEPS = 16


def _line_marker(n_steps):
    return "o" if n_steps <= MARKER_MAX_STEPS else None


def _marker_ring(style):
    """A surface-colored ring keeps markers legible where they cross a line."""
    return {"markeredgecolor": SURFACE} if style == "pypots" else {}


def _plot_style(style):
    if style not in ("pypots", None):
        raise ValueError("style must be 'pypots' or None.")
    return plt.rc_context(PYPOTS_STYLE if style == "pypots" else None)


def _colormap(style):
    return SEQUENTIAL if style == "pypots" else None


def _style_colorbar(colorbar, style):
    colorbar.ax.grid(False)
    if style == "pypots":
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(length=0, labelcolor=INK_MUTED)
        colorbar.ax.yaxis.label.set_color(INK_SECONDARY)


def _style_heatmap_axes(ax, style):
    ax.grid(False)
    if style == "pypots":
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
