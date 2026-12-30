"""Realistic synthetic inputs for the visualization review gallery.

The unit cases use a handful of points, which checks the drawing logic but hides how a
plot reads at working scale. These inputs mimic hourly multivariate data with daily
seasonality, contiguous outages and probabilistic outputs.
"""

# License: BSD-3-Clause

import numpy as np

from pypots.utils import visual
from tests.utils.visual_cases import example_history, example_study

HISTORY, HORIZON, PERIOD = 96, 24, 24


def _seasonal(rng, n_samples, n_steps, n_features):
    t = np.arange(n_steps)[None, :, None]
    phase = rng.uniform(0, 2 * np.pi, (n_samples, 1, n_features))
    level = rng.normal(0, 1, (n_samples, 1, n_features))
    daily = np.sin(2 * np.pi * t / PERIOD + phase)
    trend = 0.004 * t * rng.choice([-1, 1], (n_samples, 1, n_features))
    return level + daily + trend + 0.18 * rng.standard_normal((n_samples, n_steps, n_features))


def _outages(rng, shape, n_gaps, max_length):
    """Contiguous missing runs, with one outage shared by the first two features."""
    mask = np.zeros(shape, dtype=bool)
    n_samples, n_steps, n_features = shape
    for sample in range(n_samples):
        for feature in range(n_features):
            for _ in range(n_gaps):
                length = int(rng.integers(1, max_length + 1))
                start = int(rng.integers(0, n_steps - length))
                mask[sample, start : start + length, feature] = True
        start = int(rng.integers(0, n_steps - 12))
        mask[sample, start : start + 12, : min(2, n_features)] = True
    return mask


def _locf(series):
    filled = series.copy()
    for index in range(1, len(filled)):
        if np.isnan(filled[index]):
            filled[index] = filled[index - 1]
    return filled


def _linear(series):
    steps = np.arange(len(series))
    present = ~np.isnan(series)
    return np.interp(steps, steps[present], series[present])


def realistic_plots():
    rng = np.random.default_rng(7)
    study = example_study(100)

    # Training: both errors decrease, and the validation error rises again after the best epoch.
    epochs = np.arange(1, 41)
    validation_metric = 0.25 + 0.7 * np.exp(-epochs / 7) + 0.004 * np.maximum(epochs - 22, 0)
    training = example_history(
        epoch=epochs,
        training_loss=0.18 + 0.8 * np.exp(-epochs / 8),
        validation_metric=validation_metric,
        best_epoch=int(epochs[validation_metric.argmin()]),
    )

    # Forecasting: two features, draws whose spread grows with the horizon.
    series = _seasonal(rng, 3, HISTORY + HORIZON, 2)
    history, future = series[:, :HISTORY], series[:, HISTORY:]
    spread = 0.15 + 0.03 * np.arange(HORIZON)[None, None, :, None]
    bias = 0.25 * rng.standard_normal((3, 1, 1, 2))
    draws = future[:, None] + bias + spread * rng.standard_normal((3, 60, HORIZON, 2))

    # Imputation: one feature with natural outages and draws that widen inside gaps.
    truth = _seasonal(rng, 1, HISTORY, 1)
    gaps = _outages(rng, truth.shape, 4, 9)
    observed = np.where(gaps, np.nan, truth)
    gap_scale = 0.12 + 0.35 * gaps
    imputation_draws = np.where(
        gaps[:, None], truth[:, None] + gap_scale[:, None] * rng.standard_normal((1, 40, HISTORY, 1)), truth[:, None]
    )
    one = observed[0, :, 0]
    imputers = {
        "SAITS": np.where(gaps, truth + 0.12 * rng.standard_normal(truth.shape), truth)[0, :, 0],
        "Linear": _linear(one),
        "LOCF": _locf(one),
    }

    # Error by gap length grows with the length of the artificial run.
    dataset = _seasonal(rng, 8, HISTORY, 6)
    artificial = _outages(rng, dataset.shape, 3, 16)
    run_length = np.zeros(dataset.shape)
    for sample, feature in np.ndindex(dataset.shape[0], dataset.shape[2]):
        flags = artificial[sample, :, feature]
        edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(int), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            run_length[sample, start:stop, feature] = stop - start
    imputed = dataset + 0.04 * run_length * rng.standard_normal(dataset.shape)
    incomplete = np.where(_outages(rng, dataset.shape, 3, 14), np.nan, dataset)

    # Anomaly detection: two injected events, a residual score and a fixed threshold.
    trace = _seasonal(rng, 1, 240, 1)[0, :, 0]
    labels = np.zeros(240, dtype=int)
    for start, length, jump in ((70, 8, 2.2), (165, 14, -1.8)):
        trace[start : start + length] += jump
        labels[start : start + length] = 1
    smooth = np.convolve(trace, np.ones(PERIOD) / PERIOD, mode="same")
    scores = np.abs(trace - smooth) + 0.1 * rng.random(240)
    threshold = float(np.quantile(scores, 0.93))

    # Attention: a local band plus a daily echo, normalised per query.
    steps = np.arange(PERIOD * 2)
    distance = np.abs(steps[:, None] - steps[None, :])
    logits = -distance / 3 + 1.5 * (distance % PERIOD == 0) + 0.3 * rng.standard_normal(distance.shape)
    attention = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    # Clustering: three clusters of noisy daily profiles over two variables.
    centers = _seasonal(rng, 3, 48, 2)
    labels_cluster = np.repeat(np.arange(3), 10)
    members = centers[labels_cluster] + 0.35 * rng.standard_normal((30, 48, 2))
    members[rng.random(members.shape) < 0.05] = np.nan
    grouped = visual.clustering.clusters_for_plotting(visual.clustering.get_cluster_members(members, labels_cluster))
    # Represent each profile by six-step averages of its two variables.
    vectors = np.nanmean(members.reshape(len(members), 8, 6, 2), axis=2).reshape(len(members), -1)

    # Classification: some daily profiles are assigned to a neighboring class.
    predicted = labels_cluster.copy()
    predicted[[1, 3, 12, 25]] = [1, 1, 2, 1]

    return [
        (visual.plot_confusion_matrix, (labels_cluster, predicted), {"normalize": "true"}),
        (visual.plot_roc_curve, (labels, scores), {}),
        (visual.plot_precision_recall_curve, (labels, scores), {}),
        (visual.plot_representation, (vectors,), {"labels": labels_cluster}),
        (visual.plot_forecast, (history, draws, future), {"sample_idx": 0}),
        (visual.plot_imputation_uncertainty, (observed, imputation_draws), {}),
        (visual.plot_imputer_comparison, (one, imputers), {"ground_truth": truth[0, :, 0]}),
        (visual.plot_imputation_error_by_gap, (dataset, imputed, artificial), {}),
        (visual.plot_missing_rate, (incomplete,), {}),
        (visual.plot_gap_lengths, (incomplete[:, :, :3],), {}),
        (visual.plot_co_missingness, (incomplete,), {}),
        (visual.plot_missingness, ((~np.isnan(incomplete)).astype(int),), {"sample_idx": 0}),
        (visual.plot_anomalies, (trace, scores, threshold), {"true_anomalies": labels}),
        (visual.plot_attention, (steps, attention), {}),
        (visual.plot_clusters, ({cluster: grouped[cluster] for cluster in (0, 1)},), {}),
        (visual.plot_cluster_means, (visual.clustering.get_cluster_means(grouped),), {}),
        (visual.plot_training_curves, (training,), {}),
        (visual.plot_hpo_history, (study,), {}),
        (visual.plot_hpo_param_importances, (study,), {}),
    ]
