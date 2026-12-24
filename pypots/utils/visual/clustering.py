"""
Utilities for clustering visualization.
"""

# Created by Bhargav Vemuri <vemuri.bhargav@gmail.com> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
from matplotlib.ticker import MaxNLocator

from ._axes import _figure_legend, _panel_axes
from ._style import CATEGORICAL, INK_MUTED, UNCERTAINTY_ALPHA, _line_marker, _marker_ring, _plot_style


def _cluster_color(cluster, style):
    # Color follows the cluster label, so filtering clusters never repaints the others.
    palette = CATEGORICAL if style == "pypots" else plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return palette[int(cluster) % len(palette)]


def get_cluster_members(test_data: np.ndarray, class_predictions: np.ndarray) -> dict[int, np.ndarray]:
    """
    Subset time series array using predicted cluster membership.

    Parameters
    __________
    test_data :
        Time series array that clusterer was run on.

    class_predictions:
        Clustering results returned by a clusterer.

    Returns
    _______
    cluster_members :
        Dictionary of test data time series organized by predicted cluster membership.
    """
    cluster_members = {}
    for i in np.unique(class_predictions):
        cluster_members[i] = test_data[class_predictions == i]
    return cluster_members


def clusters_for_plotting(
    cluster_members: dict[int, np.ndarray],
) -> dict[int, dict]:
    """
    Organize clustered arrays into format ready for plotting.

    Parameters
    __________
    cluster_members :
        Output from get_cluster_members function.

    Returns
    _______
    dict_to_plot :
        Test data organized by predicted cluster and time series variable.

        structure = { 'cluster0': {'var0': [['ts0'],['ts1'],...,['tsN']],
                                   'var1': [['ts0'],['ts1'],...,['tsN']],
                                   ...
                                   'varY': [['ts0'],['ts1'],...,['tsN']]
                                  },
                      ...,
                      'clusterX': {'var0': [['ts0'],['ts1'],...,['tsM']],
                                   'var1': [['ts0'],['ts1'],...,['tsM']],
                                   ...
                                   'varY': [['ts0'],['ts1'],...,['tsM']]
                                  }
                    }

                    where
                        clusterX is number of clusters predicted (n_clusters in model)
                        varY is number of time series variables recorded
                        tsN is number of members in cluster0, tsM is number of members in clusterX, etc.

    """
    dict_to_plot = {}

    for i, members in cluster_members.items():  # i iterates clusters
        dict_to_plot[i] = {}  # one dict per cluster
        for j in members:  # j iterates members of each cluster
            temp = pd.DataFrame(j).to_dict(orient="list")  # dict of member's time series as lists (one per var)
            for key in temp:  # key is a time series var
                if key not in dict_to_plot[i]:
                    dict_to_plot[i][key] = [temp[key]]  # create entry in cluster dict for each time series var
                else:
                    dict_to_plot[i][key].append(temp[key])  # add cluster member's time series by var key
    return dict_to_plot


def plot_clusters(dict_to_plot: dict[int, dict], *, axes=None, style: str | None = "pypots") -> plt.Figure:
    """Plot the members of each cluster in one panel per variable.

    Parameters
    ----------
    dict_to_plot :
        Output from clusters_for_plotting.

    axes :
        One existing Matplotlib axes per cluster and variable pair, in
        dictionary order. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        A single figure with one panel per cluster and variable pair.
    """
    panels = [(i, j, series) for i, variables in dict_to_plot.items() for j, series in variables.items()]
    if not panels:
        raise ValueError("dict_to_plot must contain at least one cluster and variable pair.")
    with _plot_style(style):
        fig, axes = _panel_axes(len(panels), 1, axes, figsize=(10, 3 * len(panels)), layout="constrained")
        for ax, (cluster, variable, members) in zip(axes, panels):
            # Members share their cluster's slot color; thin translucent traces show spread, not identity.
            color = _cluster_color(cluster, style)
            for values in members:
                series = np.asarray(values, dtype=float)
                observed = np.isfinite(series)
                ax.plot(
                    np.flatnonzero(observed),
                    series[observed],
                    color=color,
                    linewidth=1.0,
                    alpha=0.45 if style == "pypots" else 1,
                    marker=_line_marker(len(series)),
                    markersize=2.5,
                )

            ax.set(title=f"Cluster {cluster:d}", ylabel=f"Var {variable:d}")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"n = {len(members):d}", loc="right", fontweight="normal", color=INK_MUTED)
        return fig


def get_cluster_means(dict_to_plot: dict[int, dict]) -> dict[int, dict]:
    """
    Get time series variables' mean values and 95% confidence intervals at each time point per cluster.

    Parameters
    __________
    dict_to_plot :
        Output from clusters_for_plotting function.

    Returns
    _______
    cluster_means:
        Means and CI lower and upper bounds for each time series variable per cluster.

        structure = { 'var0': {'cluster0': {'mean': [tp0,tp1,...,tpN],
                                            'CI_low': [tp0,tp1,...tpN],
                                            'CI_high': [tp0,tp1,...tpN],
                                            'n': n0
                                            },
                               ...
                               'clusterX': {'mean': [tp0,tp1,...,tpN],
                                            'CI_low': [tp0,tp1,...tpN],
                                            'CI_high': [tp0,tp1,...tpN],
                                            'n': nX
                                            }
                              },
                      ...,
                      'varY': {'cluster0': {'mean': [tp0,tp1,...,tpN],
                                            'CI_low': [tp0,tp1,...tpN],
                                            'CI_high': [tp0,tp1,...tpN],
                                            'n': n0
                                            },
                               ...
                               'clusterX': {'mean': [tp0,tp1,...,tpN],
                                            'CI_low': [tp0,tp1,...tpN],
                                            'CI_high': [tp0,tp1,...tpN],
                                            'n': nX
                                            }
                              }
                    }

                    where
                        varY is number of time series variables recorded
                        clusterX is number of clusters predicted (n_clusters in model)
                        tpN is number of time points in each time series
                        n0 is the size of cluster0, nX is the size of clusterX, etc.


    """
    cluster_means = {}

    for i, variables in dict_to_plot.items():  # iterate clusters
        for j, series in variables.items():  # iterate labs
            if j not in cluster_means:
                cluster_means[j] = {}

            cluster_means[j][i] = {}  # clusters nested within vars (reverse structure to clusters_for_plotting)

            values = pd.DataFrame(series)
            cluster_means[j][i]["mean"] = list(
                values.mean(axis=0, skipna=True)
            )  # cluster mean array of time series var
            # CI calculation, from https://stackoverflow.com/a/34474255
            (cluster_means[j][i]["CI_low"], cluster_means[j][i]["CI_high"]) = st.t.interval(
                0.95,
                values.count(axis=0) - 1,  # degrees of freedom from the observed values at each time point
                loc=cluster_means[j][i]["mean"],
                scale=values.sem(axis=0, skipna=True),
            )
            cluster_means[j][i]["n"] = len(series)  # save cluster size for downstream tasks/plotting

    return cluster_means


def plot_cluster_means(cluster_means: dict[int, dict], *, axes=None, style: str | None = "pypots") -> plt.Figure:
    """Plot cluster means and 95% confidence intervals for each variable.

    Parameters
    ----------
    cluster_means :
        Output from get_cluster_means.

    axes :
        One existing Matplotlib axes per variable, in dictionary order.
        If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        A single figure with one panel per variable.
    """
    if not cluster_means:
        raise ValueError("cluster_means must contain at least one variable.")
    with _plot_style(style):
        fig, axes = _panel_axes(len(cluster_means), 1, axes, figsize=(10, 3 * len(cluster_means)), layout="constrained")
        for ax, (variable, clusters) in zip(axes, cluster_means.items()):
            for cluster, summary in clusters.items():
                color = _cluster_color(cluster, style)
                mean, low, high = (np.asarray(summary[name], dtype=float) for name in ("mean", "CI_low", "CI_high"))
                steps = np.arange(len(mean))
                ax.fill_between(steps, low, high, color=color, alpha=UNCERTAINTY_ALPHA, linewidth=0)
                observed = np.isfinite(mean)
                ax.plot(
                    steps[observed],
                    mean[observed],
                    color=color,
                    marker=_line_marker(len(mean)),
                    label=f"Cluster {cluster:d} mean (n = {summary['n']:d})",
                    **_marker_ring(style),
                )

            ax.set(title=f"Var {variable:d}", xlabel="Timepoint")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ci_key = mpatches.Patch(color=INK_MUTED, alpha=UNCERTAINTY_ALPHA * 2, linewidth=0, label="95% CI")
        _figure_legend(fig, extra_handles=[ci_key])
        return fig
