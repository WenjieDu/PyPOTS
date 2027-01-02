"""Pay for a checkpoint only when a model follows the point-imputation contract."""

from inspect import signature

import numpy as np
from ai4ts.data_protocols.preparation.scaling import transform_values
from ai4ts.evaluation.tables import prediction_table

from pypots.utils.refusals import ineligible_model, invalid_overrides, refusal

from ...cli.workflows.model_registry import (
    filter_model_kwargs,
    get_model_class,
    instantiate_candidate,
    resolve_optimizer,
)
from ...forecasting.backtest.budget import capped_epochs
from ...forecasting.backtest.configuration import DEFAULT_EPOCHS, DEFAULT_PATIENCE
from ...model_recommendation import recommend_hyperparams
from ...utils.logging import silent_logging
from ...utils.random import set_random_seed
from ..base import BaseNNImputer

BASELINES = ("LOCF", "Mean", "Lerp")
CAUSAL_BASELINES = ("LOCF", "Mean")
CAUSAL_EXCLUSIONS = {"Lerp": "Requires a later anchor to fill a trailing gap."}
INELIGIBLE = {
    "CSDI": "returns sampled imputations",
    "GPVAE": "returns sampled imputations",
    "LIFTS": "uses its own sampling and reference-training contract",
    "TSICL": "zero-shot pretrained model with no validation-training checkpoint",
    "TRMF": "matrix factorization without the neural validation-checkpoint contract",
    "PMSI": "statistical method without the neural validation-checkpoint contract",
    "TOTEM": "selects its vector-quantized autoencoder on full reconstruction and quantization loss",
    "CSAI": "re-masks validation inputs and selects on its own resampled holdouts",
}


class IneligibleImputer(ValueError):
    """The model does not fit the neural point-imputation protocol."""


def model_class(name):
    cls = get_model_class("imputation", name)
    if name in INELIGIBLE or not issubclass(cls, BaseNNImputer):
        why = INELIGIBLE.get(name, "fit-free method outside the three required baselines")
        raise ineligible_model(IneligibleImputer, name, f"{name} cannot be a candidate: {why}")
    parameters = signature(cls).parameters
    if "training_time_limit" not in parameters or ("validation_metric" not in parameters and name != "USGAN"):
        why = "does not expose validation-holdout selection and bounded training"
        raise ineligible_model(IneligibleImputer, name, f"{name} cannot be a candidate: {why}")
    return cls


def candidate_config(name, cls, train, overrides, max_epochs):
    n_samples, n_steps, n_features = train.shape
    config = recommend_hyperparams(
        "imputation", name, n_steps, n_features, n_samples, missing_rate=float(np.isnan(train).mean())
    )
    params = {
        key: value
        for section in ("model", "training")
        for key, value in config[section].items()
        if key != "name" and not (isinstance(value, str) and value.startswith("<"))
    }
    accepted = signature(cls).parameters
    params = {key: value for key, value in params.items() if key in accepted}
    defaults = {"FITS": {"cut_freq": min(16, n_steps // 2 + 1)}}
    params = {**defaults.get(name, {}), **params, **overrides}
    for key, size in (("n_steps", n_steps), ("n_features", n_features)):
        if key in accepted and params.get(key, size) != size:
            raise refusal(
                ValueError(f"{name} {key} differs from the plan dimension {size}."),
                "CANDIDATE_OVERRIDE_INVALID",
                variant="rerun",
                details={"field": "dimensions"},
            )
    epochs = capped_epochs(name, overrides.get("epochs", max_epochs), max_epochs)
    params.update(epochs=epochs, patience=overrides.get("patience", DEFAULT_PATIENCE))
    if "validation_metric" in accepted:
        params["validation_metric"] = "MAE"
    if params["patience"] is not None:
        params["patience"] = min(params["patience"], epochs)
    return filter_model_kwargs(cls, params, strict=True)


def build_model(cls, params, device, seed, seconds=None):
    kwargs = dict(params, device=device, saving_path=None, model_saving_strategy=None, training_time_limit=seconds)
    optimizer = kwargs.get("optimizer")
    if optimizer is not None:
        optimizer_class, options = resolve_optimizer(optimizer, "optimizer")
        kwargs["optimizer"] = optimizer_class(**options)
    if kwargs.get("training_loss") is None:
        kwargs.pop("training_loss", None)
    if kwargs.get("optimizer") is None:
        kwargs.pop("optimizer", None)
    set_random_seed(seed)
    model = instantiate_candidate(cls, kwargs)
    model._raise_on_training_error = True
    return model


@silent_logging()
def validate_candidates(source, plan, candidates, *, configs=None, max_epochs=DEFAULT_EPOCHS, seed=2024, device="cpu"):
    """Validate imputer constructors on the same scaled training input as selection."""
    from ai4ts.evaluation.imputation import prepare_training

    configs = configs or {}
    if set(configs) - set(candidates):
        raise invalid_overrides("Model overrides must name a requested neural candidate.")
    if candidates:
        train, scaler = prepare_training(source, plan)
        values = transform_values(train.values, scaler)
        for name in candidates:
            cls = model_class(name)
            config = candidate_config(name, cls, values, configs.get(name, {}), max_epochs)
            build_model(cls, config, device, seed)


def window_table(model, inputs, positions, scaler):
    """Convert the PyPOTS imputation result from model scale to protocol scale."""
    values = model.predict({"X": inputs})["imputation"]
    extract = positions.from_queries if positions.settings["context"] == "causal" else positions.from_windows
    return prediction_table(positions, extract(transform_values(values, scaler, inverse=True)))


def causal_baseline_predictions(name, inputs):
    """Predict scaled causal queries with independent LOCF or the training feature means."""
    if name == "Mean":
        # The training mean is zero in standardized units.
        return np.where(np.isnan(inputs), 0, inputs)
    if name == "LOCF":
        return get_model_class("imputation", name)().predict({"X": inputs})["imputation"]
    raise ValueError(f"{name} is not a causal imputation baseline.")


def baseline_predictions(name, split, scaler):
    """Fill each series of SPLIT as one line, in original units. Windows are cut for models; a simple rule needs none.

    Delivery uses the same function, so that a score describes the values that are delivered.
    """
    inputs = transform_values(split.values, scaler)
    model, filled = get_model_class("imputation", name)(), np.full_like(inputs, np.nan)
    for _, indices in split.entity_indices():
        filled[indices] = model.predict({"X": inputs[indices][None]})["imputation"][0]
    return transform_values(filled, scaler, inverse=True)


def baseline_tables(split, positions, scaler):
    """Evaluate the eligible PyPOTS baselines on SPLIT: the masked windows of a role, or its causal queries."""
    if positions.settings["context"] == "causal":
        inputs = transform_values(split.values, scaler)
        return {
            name: prediction_table(
                positions,
                positions.from_queries(
                    transform_values(causal_baseline_predictions(name, inputs), scaler, inverse=True)
                ),
            )
            for name in CAUSAL_BASELINES
        }
    return {
        name: prediction_table(positions, positions.from_windows(baseline_predictions(name, split, scaler)))
        for name in BASELINES
    }
