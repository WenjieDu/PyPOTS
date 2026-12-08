"""Train PyPOTS detectors on unlabelled windows and extract raw row scores."""

from inspect import signature
from time import monotonic

import numpy as np
from ai4ts.data_protocols.preparation.scaling import fit_scaler, transform_values
from ai4ts.evaluation.anomaly import score
from ai4ts.evaluation.tables import prediction_table

from pypots.utils.refusals import refusal

from ...cli.workflows.model_registry import filter_model_kwargs, get_model_class
from ...imputation.backtest.candidates import build_model
from ...model_recommendation import recommend_hyperparams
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
    defaults = {
        "DLinear": {"moving_avg_window_size": 3},
        "SegRNN": {"seg_len": next(step for step in (8, 4, 2, 1) if width % step == 0), "d_model": 32},
    }
    params = {**params, **defaults.get(name, {}), **overrides}
    # The constructor requires this rate for its legacy binary API. Raw scoring never uses it.
    params.update(n_steps=width, n_features=features, anomaly_rate=0.01, epochs=min(params.get("epochs", limit), limit))
    patience = overrides.get("patience")
    params["patience"] = min(patience, params["epochs"]) if patience is not None else params["epochs"]
    params["verbose"] = False
    return filter_model_kwargs(cls, params, strict=True)


def _candidate_settings(name, overrides):
    cls = get_model_class("anomaly_detection", name)
    if not issubclass(cls, BaseNNDetector) or "return_scores" not in signature(cls.predict).parameters:
        raise ValueError(f"{name} does not expose threshold-free reconstruction scores.")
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


def _training_windows(train, width, cap):
    scaler = fit_scaler(train, [str(i) for i in range(train.shape[1])])
    windows = _windows(transform_values(train, scaler), width)
    windows = windows[np.isfinite(windows).any(axis=(1, 2))]
    if cap is not None and len(windows) > cap:
        windows = windows[np.linspace(0, len(windows) - 1, cap, dtype=int)]
    return windows, scaler


def validate_candidates(source, plan, candidates, *, configs=None, window=32, max_epochs=10, device="cpu"):
    """Validate detector constructors for the planned validation entities."""
    from ai4ts.evaluation.anomaly import build_positions

    configs = configs or {}
    if set(configs) - set(candidates):
        raise refusal(
            ValueError("Only requested neural candidates accept constructor overrides."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "candidate", "check": "requested"},
        )
    if candidates:
        _, inputs = build_positions(source, plan, "val")
        for name in candidates:
            cls, overrides, cap = _candidate_settings(name, configs.get(name, {}))
            for item in inputs:
                train, _ = _training_windows(item.train, window, cap)
                config = _config(name, cls, train, overrides, max_epochs)
                build_model(cls, config, device, plan["seed"])


def neural_scores(name, inputs, output, state, seconds, *, load=False):
    """Fit one detector per entity or use its frozen point-protocol checkpoint."""
    identity = state["identity"]
    cls, overrides, cap = _candidate_settings(name, state["configs"].get(name, {}))
    started = monotonic()
    arrays, configurations = [], {}
    for index, item in enumerate(inputs):
        train, values = item.train, item.values
        width = identity["window"]
        train_windows, scaler = _training_windows(train, width, cap)
        config = _config(name, cls, train_windows, overrides, identity["max_epochs"])
        checkpoint = output / f"entity-{index}.pypots"
        remaining = seconds - (monotonic() - started)
        if not load and remaining <= 0:
            raise ValueError(f"Neural budget exhausted before fitting {item.entity}.")
        share = remaining / (len(inputs) - index)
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
        scores = model.predict({"X": _windows(transform_values(values, scaler), width)}, return_scores=True)
        arrays.append(scores["anomaly_score"].ravel()[: len(values)])
        configurations[item.entity] = {"parameters": config, "train_windows": len(train_windows)}
        if not load:
            configurations[item.entity].update(epochs=model._epochs_completed, best_epoch=model.best_epoch)
    return np.concatenate(arrays), {"entity_configs": configurations}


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
