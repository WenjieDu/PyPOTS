"""Fit-free forecasting baselines for backtest selection and test."""

# License: BSD-3-Clause
from time import monotonic

import numpy as np
from ai4ts.evaluation.tables import (
    FALLBACK_ENTITY_MEAN,
    FALLBACK_GLOBAL_MEAN,
    FALLBACK_REFERENCE,
    prediction_table,
)

from pypots.utils.refusals import refusal

_PERSISTENCE = "persistence"
_SEASONAL_NAIVE = "seasonal_naive"
SCORED_BASELINES = (
    (_PERSISTENCE, "Carries forward the last finite observation, using a training mean when history is unavailable."),
    (
        _SEASONAL_NAIVE,
        "Repeats the last season (a day, or a week of daily data, by default), using persistence when a value is unavailable.",
    ),
)


def baseline_predictions(raw, positions, train_rows, period, *, timings=None):
    """Return fit-free persistence and seasonal-naive tables for the protocol positions."""
    started = monotonic()
    registry = positions.registry
    targets = registry.target_features
    id_col = registry.column_roles["sample_id_col"]
    groups = raw.groupby(id_col, sort=False) if id_col else [(0, raw)]
    global_means = raw.loc[raw.index.isin(train_rows), targets].mean().to_numpy()
    cold_entities = set()
    rows = {}
    values = {}
    last_valid = {}
    means = {}
    for entity, group in groups:
        rows[entity] = dict(zip(group.index, range(len(group))))
        series = group[targets].to_numpy(dtype=np.float64)
        values[entity] = series
        last_valid[entity] = np.maximum.accumulate(
            np.where(np.isfinite(series), np.arange(len(series))[:, None], -1), axis=0
        )
        train = series[group.index.isin(train_rows)]
        if train.size:
            count = np.isfinite(train).sum(axis=0)
            means[entity] = np.divide(
                np.nansum(train, axis=0), count, out=np.full(len(targets), np.nan), where=count > 0
            )
        else:
            cold_entities.add(entity)
            means[entity] = global_means

    columns = np.arange(len(targets))
    shape = positions.truth.shape
    persistence = np.full(shape, np.nan)
    persistence_fallback = np.zeros(shape, dtype=np.uint8)
    for entry in registry.entries:
        entity, index = entry.original_sample_id, entry.window_id
        origin_row = entry.row_indices[-1]
        origin = rows[entity][origin_row]
        if origin != entry.forecast_origin:
            raise refusal(
                ValueError("Forecast history includes excluded rows. Regenerate a chronological AI4TS split."),
                "SPLIT_POLICY_UNSUPPORTED",
                variant="choice",
                details={"operation": "forecast_baselines", "boundary": "history_origin"},
            )
        latest = last_valid[entity][origin]
        persistence[index] = np.where(latest >= 0, values[entity][latest, columns], means[entity])
        mean_code = FALLBACK_GLOBAL_MEAN if entity in cold_entities else FALLBACK_ENTITY_MEAN
        persistence_fallback[index] = np.where(latest < 0, mean_code, 0)
    if not np.isfinite(persistence[positions.mask]).all():
        raise refusal(
            ValueError(
                "Persistence has no observed history or finite entity training mean at a scorable position. "
                "Use a split and target with observed training history for every validation entity."
            ),
            "SPLIT_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"unit": "observations"},
        )
    persistence_table = prediction_table(positions, persistence, fallback=persistence_fallback)
    if timings is not None:
        timings[_PERSISTENCE] = monotonic() - started

    started = monotonic()
    offsets = np.array(
        [max(h - period * ((h + period - 1) // period), -len(raw)) for h in range(1, registry.n_pred_steps + 1)]
    )
    seasonal = np.full(shape, np.nan)
    seasonal_fallback = np.zeros(shape, dtype=np.uint8)
    for entry in registry.entries:
        entity, index = entry.original_sample_id, entry.window_id
        seasonal_positions = entry.forecast_origin + offsets
        observed = values[entity][np.maximum(seasonal_positions, 0)]
        available = (seasonal_positions[:, None] >= 0) & np.isfinite(observed)
        seasonal[index] = np.where(available, observed, persistence[index])
        seasonal_fallback[index] = np.where(available, 0, FALLBACK_REFERENCE)
    seasonal_table = prediction_table(positions, seasonal, fallback=seasonal_fallback)
    if timings is not None:
        timings[_SEASONAL_NAIVE] = monotonic() - started
    return {_PERSISTENCE: persistence_table, _SEASONAL_NAIVE: seasonal_table}
