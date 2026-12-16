"""Prepare plan-bound forecasting tensors for PyPOTS models."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.evaluation.positions import read_forecast_source, seasonal_period

__all__ = ["seasonal_period"]


def _prepare(source, plan, role, state=None):
    params = plan["parameters"]
    return prepare_for_pypots(
        csv_path=source,
        task="forecasting",
        set_type=role,
        preprocessing="standard-v1",
        missing_rate=params["missing_rate"],
        seed=params["seed"],
        ingestion_plan=plan,
        task_state=state,
        scaler_state=state["scaler_state"] if state is not None else None,
    )


def prepare_validation(source, plan):
    """Prepare only training and validation windows for model selection."""
    train = _prepare(source, plan, "train")
    val = _prepare(source, plan, "val", train["task_state"])
    return train, val, read_forecast_source(source, plan, "val")


def prepare_test(source, plan, state):
    """Prepare held-out windows with the frozen training state."""
    return _prepare(source, plan, "test", state), read_forecast_source(source, plan, "test")


def model_data(prepared, variant):
    """Use natural gaps and choose target-only channels by registry name."""
    inputs = prepared["X_ori"]
    registry = prepared["registry"]
    if variant == "targets_only":
        inputs = inputs[..., [registry.feature_columns.index(name) for name in registry.target_features]]
    truth = prepared["X_pred"]
    valid = prepared["X_pred_valid_mask"]
    if not valid.all():
        truth = np.where(valid, truth, np.nan)
    return {"X": inputs, "X_pred": truth}


def validation_lead_coverage(source, plan, task_state, registry):
    """Count natural validation exposures of each numeric known-future column.

    Pass the authenticated selection plan, task_state.json and val_registry.json
    as dictionaries. Reuse the training scaler; never prepare test or fit again.
    Overlapping windows count once per exposure, not once per source row.
    """
    # The validation pipeline itself revalidates the plan against this source.
    prepared = _prepare(source, plan, "val", task_state)
    actual = prepared["registry"]
    if actual.to_dict() != registry:
        raise ValueError("The validation window registry differs from the frozen selection.")
    horizon = actual.n_pred_steps
    leads = prepared["X_ori"][:, -horizon:, :]
    columns = {}
    known = plan["request"].get("covariates") or {}
    for name in plan["roles"]["feature_cols"]:
        declaration = known.get(name, {})
        if declaration.get("role") == "known" and declaration.get("kind") == "numeric":
            values = leads[:, :, actual.feature_columns.index(f"{name}@lead")]
            columns[name] = {"missing": int(np.isnan(values).sum()), "total": int(values.size)}
    return {"windows": len(leads), "columns": columns}
