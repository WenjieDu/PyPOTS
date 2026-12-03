"""Shared styling and semantic colors for the plotting utilities."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
from matplotlib import cycler

OKABE_ITO = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#000000")

SEMANTIC_COLORS = {
    "observed": "#000000",
    "ground_truth": "#009E73",
    "imputed": "#0072B2",
    "forecast": "#D55E00",
    "uncertainty": "#56B4E9",
    "true_anomaly": "#E69F00",
    "predicted_anomaly": "#CC79A7",
    "anomaly_score": "#4A4A4A",
}
HEATMAP_COLORMAP = "viridis"
RATE_COLORMAP = "cividis"

PYPOTS_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "axes.prop_cycle": cycler(color=OKABE_ITO),
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#D8D8D8",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.dpi": 110,
}


def _plot_style(style):
    if style not in ("pypots", None):
        raise ValueError("style must be 'pypots' or None.")
    return plt.rc_context(PYPOTS_STYLE if style == "pypots" else None)
