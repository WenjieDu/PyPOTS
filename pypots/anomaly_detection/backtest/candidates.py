"""Train PyPOTS detectors on unlabelled windows and extract raw row scores."""

from inspect import signature
from time import monotonic

import numpy as np
from ai4ts.data_protocols.preparation.scaling import fit_scaler, transform_values
from ai4ts.evaluation.anomaly import score
from ai4ts.evaluation.tables import prediction_table

from pypots.utils.refusals import ineligible_model, invalid_overrides, refusal

from ...cli.workflows.model_registry import filter_model_kwargs, get_model_class
from ...forecasting.backtest.budget import capped_epochs, training_end
from ...forecasting.backtest.configuration import DEFAULT_EPOCHS, DEFAULT_PATIENCE
from ...imputation.backtest.candidates import build_model
from ...model_recommendation import recommend_hyperparams
from ...utils.logging import silent_logging
from ..base import BaseNNDetector


def _windows(values, width):
    padding = -len(values) % width
    return np.pad(values, ((0, padding), (0, 0)), constant_values=np.nan).reshape(-1, width, values.shape[1])


def _config(name, cls, windows, overrides, limit):
    n_samples, width, features = windows.shape
    accepted = signature(cls).parameters
    recommendation = recommend_hyperparams(
        "anomaly_detection", name, width, features, n_samples, missing_rate=float(np.isnan(windows).mean())
    )
    params = {
        key: value
        for section in ("model", "training")
        for key, value in recommendation[section].items()
        if key in accepted and not (isinstance(value, str) and value.startswith("<"))
    }
    defaults = {"SegRNN": {"d_model": 32}}
    params = {**params, **defaults.get(name, {}), **overrides}
    # The constructor requires this rate for its legacy binary API. Raw scoring never uses it.
    epochs = capped_epochs(name, params.get("epochs", limit), limit)
    params.update(n_steps=width, n_features=features, anomaly_rate=0.01, epochs=epochs)
    patience = overrides.get("patience", DEFAULT_PATIENCE)
    params["patience"] = min(patience, params["epochs"]) if patience is not None else None
    params["verbose"] = False
    return filter_model_kwargs(cls, params, strict=True)


def _candidate_settings(name, overrides):
    cls = get_model_class("anomaly_detection", name)
    if not issubclass(cls, BaseNNDetector) or "return_scores" not in signature(cls.predict).parameters:
        raise ineligible_model(ValueError, name, f"{name} does not expose threshold-free reconstruction scores.")
    overrides = overrides.copy()
    cap = overrides.pop("train_windows", None)
    if cap is not None and (type(cap) is not int or cap < 1):
        raise refusal(
            ValueError("train_windows must be a positive integer."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "train_windows", "check": "positive_integer", "minimum": 1},
        )
    return cls, overrides, cap


def _groups(inputs, separate):
    """Series that share one detector: all with the same number of features, or each alone when trained separately."""
    groups = {}
    for index, item in enumerate(inputs):
        groups.setdefault(index if separate else item.train.shape[1], []).append(item)
    return list(groups.values())


def _training_windows(group, width, cap):
    """Windows of every series, each scaled by its own training values so that no series dominates by its units."""
    scalers = [fit_scaler(item.train, [str(i) for i in range(item.train.shape[1])]) for item in group]
    windows = np.concatenate(
        [_windows(transform_values(item.train, scaler), width) for item, scaler in zip(group, scalers)]
    )
    windows = windows[np.isfinite(windows).any(axis=(1, 2))]
    if cap is not None and len(windows) > cap:
        windows = windows[np.linspace(0, len(windows) - 1, cap, dtype=int)]
    return windows, scalers


@silent_logging()
def validate_candidates(
    source,
    plan,
    candidates,
    *,
    configs=None,
    window=32,
    max_epochs=DEFAULT_EPOCHS,
    device="cpu",
    detector_per_entity=False,
):
    """Validate detector constructors for the planned validation entities."""
    from ai4ts.evaluation.anomaly import build_positions

    configs = configs or {}
    if set(configs) - set(candidates):
        raise invalid_overrides("Only requested neural candidates accept constructor overrides.")
    if candidates:
        _, inputs = build_positions(source, plan, "val")
        for name in candidates:
            cls, overrides, cap = _candidate_settings(name, configs.get(name, {}))
            for group in _groups(inputs, detector_per_entity or plan["mode"] == "single"):
                train, _ = _training_windows(group, window, cap)
                config = _config(name, cls, train, overrides, max_epochs)
                build_model(cls, config, device, plan["seed"])


def neural_scores(name, inputs, output, state, seconds, *, load=False):
    """Fit one detector for the series that share it, or use its frozen point-protocol checkpoint."""
    identity = state["identity"]
    cls, overrides, cap = _candidate_settings(name, state["configs"].get(name, {}))
    started = monotonic()
    width = identity["window"]
    groups = _groups(inputs, identity.get("detector_per_entity") or state["mode"] == "single")
    arrays, models = {}, []
    for index, group in enumerate(groups):
        entities = [item.entity for item in group]
        train_windows, scalers = _training_windows(group, width, cap)
        config = _config(name, cls, train_windows, overrides, identity["max_epochs"])
        checkpoint = output / f"model-{index}.pypots"
        remaining = seconds - (monotonic() - started)
        if not load and remaining <= 0:
            raise ValueError(f"Neural budget exhausted before fitting {', '.join(entities)}.")
        share = remaining / (len(groups) - index)
        limit = max(1, int(share)) if not load else None
        deadline = monotonic() + share
        model = build_model(cls, config, identity["device"], identity["seed"], limit)
        if load:
            model.load(str(checkpoint))
        else:
            model._backtest_budget_remaining = lambda deadline=deadline: deadline - monotonic()
            model.fit({"X": train_windows})
            if state["mode"] == "point":
                pending = checkpoint.with_name("." + checkpoint.name)
                model.save(str(pending), overwrite=True)
                pending.replace(checkpoint)
        for item, scaler in zip(group, scalers):
            windows = _windows(transform_values(item.values, scaler), width)
            scores = model.predict({"X": windows}, return_scores=True)
            arrays[item.entity] = scores["anomaly_score"].ravel()[: len(item.values)]
        models.append({"entities": entities, "parameters": config, "train_windows": len(train_windows)})
        if not load:
            models[-1].update(training_end(model, config["epochs"]))
    return np.concatenate([arrays[item.entity] for item in inputs]), {"models": models}


def _identity(external):
    return {name: {"kind": adapter.kind, **adapter.metadata} for name, adapter in external.items()}


def _run_one(name, folder, inputs, positions, state, external, budget, *, testing=False, threshold=None):
    adapter = external.get(name)
    row = {"method": name, "kind": adapter.kind if adapter else "trained", "status": "evaluated"}
    if adapter:
        row["details"] = adapter.metadata
    if adapter is None and not (testing and state["mode"] == "point") and budget <= 0:
        return {**row, "status": "over_budget", "elapsed_seconds": 0.0}, None
    started = monotonic()
    table = None
    try:
        if adapter:
            if adapter.describe is not None:
                row["details"] = {
                    **adapter.metadata,
                    "reference_modes": {item.entity: adapter.describe(item) for item in inputs},
                }
            scores = [np.asarray(adapter.predict(item)) for item in inputs]
            if any(array.shape != (len(item.values),) for array, item in zip(scores, inputs)):
                raise ValueError("External detector must return one score per evaluation row of each entity.")
            values = np.concatenate(scores)
        else:
            values, details = neural_scores(
                name, inputs, folder, state, budget, load=testing and state["mode"] == "point"
            )
            row["details"] = details
        table = prediction_table(positions, values)
        if state["mode"] != "unlabelled":
            row["metrics"] = score(table, positions, threshold=threshold)
    except Exception as exc:
        if row["kind"] == "fit_free":
            raise
        row.update(status="failed", message=f"{type(exc).__name__}: {exc}")
        table = None
    row["elapsed_seconds"] = monotonic() - started
    return row, table
