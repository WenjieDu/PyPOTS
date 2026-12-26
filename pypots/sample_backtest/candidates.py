"""Adapt public PyPOTS models to keyed sample predictions."""

from dataclasses import dataclass, replace
from importlib.util import find_spec
from inspect import signature
from time import monotonic

import numpy as np
from ai4ts.data_protocols.preparation.scaling import fit_scaler, transform_values
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from pypots.utils.refusals import ineligible_model, invalid_overrides, missing_options, refusal

from ..cli.workflows.model_registry import instantiate_candidate
from ..forecasting.backtest.budget import training_end
from ..forecasting.backtest.configuration import DEFAULT_EPOCHS, DEFAULT_PATIENCE
from ..model_recommendation import recommend_hyperparams
from ..model_registry import get_model_class
from ..utils.logging import silent_logging
from ..utils.random import set_random_seed

REPRESENTATION = {"classification": "TS2Vec-LR", "clustering": "TS2Vec-KMeans"}


class IneligibleSampleCandidate(ValueError):
    """A requested model does not meet the sample backtest contract."""


@dataclass(frozen=True)
class SamplePrediction:
    """Candidate output in the input sample order."""

    predictions: np.ndarray
    probabilities: np.ndarray | None = None
    features: np.ndarray | None = None


def ineligible_models(task):
    """Report known exclusions before any model construction."""
    if task != "classification":
        return {}
    excluded = {
        "TS2Vec": "Its classifier head depends on training representations absent from its checkpoint; use TS2Vec-LR."
    }
    if find_spec("torch_geometric") is None:
        excluded["Raindrop"] = "Requires the optional torch_geometric package."
    return excluded


def neural_class(task, name):
    excluded = ineligible_models(task)
    if name in excluded:
        raise ineligible_model(IneligibleSampleCandidate, name, f"{name} cannot be a candidate: {excluded[name]}")
    if name == REPRESENTATION[task]:
        return get_model_class("representation", "TS2Vec")
    try:
        return get_model_class(task, name)
    except ValueError as error:
        if getattr(error, "reason", None) == "MODEL_NAME_UNKNOWN":
            raise refusal(IneligibleSampleCandidate(str(error)), "MODEL_NAME_UNKNOWN", variant="correct") from error
        raise IneligibleSampleCandidate(str(error)) from error


def model_config(cls, task, name, train, plan, overrides, max_epochs):
    samples, steps, features = train.shape
    encoder = name == REPRESENTATION[task]
    if encoder and steps < 2:
        raise refusal(
            IneligibleSampleCandidate(f"{name} requires samples of at least two time steps, and these hold {steps}."),
            "DATASET_INVALID",
            variant="sample_steps",
            details={"check": "sample_steps", "expected": "at least 2", "actual": str(steps)},
        )
    classes = len(plan["classes"])
    recommended = recommend_hyperparams(
        "representation" if encoder else task,
        cls.__name__,
        steps,
        features,
        samples,
        missing_rate=float(np.isnan(train).mean()),
        n_classes=classes or None,
    )
    accepted = signature(cls).parameters
    dimensions = {"n_steps": steps, "n_features": features, "n_classes": classes, "n_clusters": plan["n_clusters"]}
    locked = {key: value for key, value in dimensions.items() if key in accepted}
    reserved = {"device", "saving_path", "model_saving_strategy", "training_time_limit"}
    if reserved & overrides.keys() or any(overrides.get(key, value) != value for key, value in locked.items()):
        raise refusal(
            ValueError(f"{name} overrides cannot change the plan dimensions, device, time budget or checkpoint path."),
            "CANDIDATE_OVERRIDE_INVALID",
            variant="rerun",
            message="Candidate overrides conflict with protected plan settings.",
            details={"candidate": name},
        )
    unknown = overrides.keys() - accepted.keys()
    if unknown:
        raise invalid_overrides(f"Unknown {name} options: {', '.join(sorted(unknown))}.", constructor=True)
    model = {
        key: value
        for key, value in recommended["model"].items()
        if key in accepted and key != "name" and not (isinstance(value, str) and value.startswith("<"))
    }
    defaults = {
        "BRITS": {"rnn_hidden_size": 32},
        "CRLI": {"n_generator_layers": 1, "rnn_hidden_size": 32},
        "VaDER": {"rnn_hidden_size": 32, "d_mu_stddev": 8},
        "TS2Vec": {"d_hidden": 32, "n_output_dims": 32, "n_layers": 2},
    }
    config = {**model, **defaults.get(cls.__name__, {}), **overrides, **locked}
    config["epochs"] = min(config.get("epochs", max_epochs), max_epochs)
    if type(config["epochs"]) is not int or config["epochs"] < 1:
        raise refusal(
            ValueError(f"Set a positive integer for the epochs of {name}."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "epochs", "check": "positive_integer", "minimum": 1},
        )
    patience = overrides.get("patience", DEFAULT_PATIENCE)
    config["patience"] = min(patience, config["epochs"]) if patience is not None else None
    if "batch_size" not in config:
        config["batch_size"] = recommended["training"].get("batch_size", 32)
    required = [
        key
        for key, parameter in accepted.items()
        if parameter.default is parameter.empty
        and key not in config
        and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    ]
    if required:
        raise missing_options(IneligibleSampleCandidate, name, required)
    return config


def _scaled(train, values):
    """The training split and VALUES, scaled by each feature's training mean and standard deviation."""
    rows = np.asarray(train.values, dtype=np.float64).reshape(-1, train.values.shape[-1])
    # A feature that training never observes keeps its values: nothing is known about its scale.
    rows = np.where(np.isfinite(rows).any(axis=0), rows, 0.0)
    scaler = fit_scaler(rows, [str(index) for index in range(rows.shape[1])])
    return replace(train, values=transform_values(train.values, scaler)), transform_values(values, scaler)


def _inputs(values, labels=None):
    inputs = {"X": values.astype(np.float32, copy=False)}
    if labels is not None:
        inputs["y"] = labels
    return inputs


def _model(cls, config, device, seed, seconds=None):
    set_random_seed(seed)
    model = instantiate_candidate(
        cls, dict(config, device=device, saving_path=None, model_saving_strategy=None, training_time_limit=seconds)
    )
    model._raise_on_training_error = True
    return model


def _predict(model, name, task, train, values, plan, folder):
    inputs = _inputs(values)
    if name == REPRESENTATION[task]:
        embeddings = model.represent(_inputs(train.values), encoding_window="full_series")
        evaluation = model.represent(inputs, encoding_window="full_series")
        if task == "classification":
            head = LogisticRegression(max_iter=1000, random_state=plan["seed"]).fit(embeddings, train.labels)
            return SamplePrediction(head.predict(evaluation), head.predict_proba(evaluation))
        head = KMeans(n_clusters=plan["n_clusters"], random_state=plan["seed"], n_init=10).fit(embeddings)
        return SamplePrediction(head.predict(evaluation), features=evaluation)
    if task == "classification":
        result = model.predict(inputs)
        return SamplePrediction(result["classification"], result.get("classification_proba"))
    if name == "CRLI":
        centers = np.load(folder / "centers.npy", allow_pickle=False)
        result = model.predict(inputs, return_latent_vars=True, cluster_centers=centers)
        return SamplePrediction(result["clustering"], features=result["latent_vars"]["clustering_latent"])
    result = model.predict(inputs, return_latent_vars=True)
    return SamplePrediction(result["clustering"], features=result["latent_vars"]["mu_tilde"])


@silent_logging()
def validate_candidates(source, plan, candidates, *, configs=None, max_epochs=DEFAULT_EPOCHS, device="cpu"):
    """Validate sample-model constructors using the planned training role."""
    from ai4ts.evaluation.samples import load_split

    configs = configs or {}
    if set(configs) - set(candidates) or any(not isinstance(value, dict) for value in configs.values()):
        raise invalid_overrides("Configs must map requested neural candidate names to constructor options.")
    if candidates:
        task = plan["protocol"]
        train = load_split(source, plan, "train")
        for name in candidates:
            cls = neural_class(task, name)
            config = model_config(cls, task, name, train.values, plan, configs.get(name, {}), max_epochs)
            _model(cls, config, device, plan["seed"])


def fit_neural(name, train, validation, plan, identity, overrides, folder, seconds):
    """Fit once, publish native model state, and predict validation rows."""
    started = monotonic()
    task = plan["protocol"]
    cls = neural_class(task, name)
    config = model_config(cls, task, name, train.values, plan, overrides, identity["max_epochs"])
    train, validation_values = _scaled(train, validation.values)
    model = _model(cls, config, identity["device"], plan["seed"], max(1, int(seconds)))
    model._backtest_budget_remaining = lambda: seconds - (monotonic() - started)
    encoder = name == REPRESENTATION[task]
    fit = _inputs(train.values, None if encoder else train.labels)
    validation_set = None if encoder else _inputs(validation_values, validation.labels)
    model.fit(fit, validation_set)
    if name == "CRLI":
        # CRLI's public fit does not fit the downstream k-means estimator.
        model.predict(fit)
        core = model.model.module if isinstance(model.device, list) else model.model
        np.save(folder / "centers.npy", core.kmeans.cluster_centers_, allow_pickle=False)
    result = _predict(model, name, task, train, validation_values, plan, folder)
    model.save(str(folder / "model.pypots"))
    details = {
        "config": config,
        **training_end(model, config["epochs"]),
        "scaling": "training mean and standard deviation of each feature",
        "n_parameters": sum(parameter.numel() for parameter in model.model.parameters()),
        "missing_values": "native",
        "variable_length": False,
    }
    if encoder:
        details.update(encoder="TS2Vec", head="logistic regression" if task == "classification" else "k-means")
    if task == "clustering":
        details["silhouette_space"] = (
            "TS2Vec full-series embeddings"
            if encoder
            else "CRLI clustering latent"
            if name == "CRLI"
            else "VaDER latent means"
        )
    return result, details


def predict_neural(record, train, values, plan, identity, folder):
    """Predict from a saved PyPOTS checkpoint and its training-bound head."""
    task, name = plan["protocol"], record["method"]
    cls = neural_class(task, name)
    model = _model(cls, record["config"], identity["device"], plan["seed"])
    model.load(str(folder / "model.pypots"))
    if "scaling" in record:  # A model selected before inputs were scaled reads the original values.
        train, values = _scaled(train, values)
    return _predict(model, name, task, train, values, plan, folder)
