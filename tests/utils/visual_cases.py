"""Small example inputs shared by the visualization tests."""

# License: BSD-3-Clause

import numpy as np

from pypots.utils import visual


def example_plots():
    observed = np.array([0.0, 1.0, np.nan, np.nan, 2.0, 3.0])
    truth = np.array([0.0, 1.0, 1.5, 1.2, 2.0, 3.0])
    draws = np.stack([np.where(np.isnan(observed), truth + offset, observed) for offset in [-0.4, 0.1, 0.6]])
    dataset = np.stack([observed, np.roll(observed, 1)], axis=-1)
    cluster = {0: {0: [truth, truth + 0.5]}, 1: {0: [truth + 1.5, truth + 1.8]}}
    return [
        (visual.plot_anomalies, (truth, [0.1, 0.2, 0.8, 0.6, 0.4, 0.1], 0.5), {"true_anomalies": [0, 1, 1, 0, 0, 0]}),
        (visual.plot_attention, (np.arange(6), np.arange(36).reshape(6, 6) / 36), {}),
        (visual.plot_cluster_means, (visual.clustering.get_cluster_means(cluster),), {}),
        (visual.plot_clusters, (cluster,), {}),
        (visual.plot_co_missingness, (dataset,), {}),
        (visual.plot_forecast, (observed, draws[None, :, -3:, None], truth[-3:]), {}),
        (visual.plot_gap_lengths, (dataset,), {}),
        (visual.plot_imputation_error_by_gap, (truth, draws[0], np.isnan(observed)), {}),
        (visual.plot_imputation_uncertainty, (observed, draws[None, :, :, None]), {}),
        (
            visual.plot_imputer_comparison,
            (observed, {"Method A": draws[0], "Method B": draws[2]}),
            {"ground_truth": truth},
        ),
        (visual.plot_missing_rate, (dataset,), {}),
        (visual.plot_missingness, (~np.isnan(dataset),), {}),
    ]
