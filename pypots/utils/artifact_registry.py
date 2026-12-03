"""Trusted model identities and constructor arguments for artifact restoration."""

# License: BSD-3-Clause

from inspect import Parameter, signature
from re import fullmatch

from ._model_registry import get_model_class, list_available_models
from .artifact import TASKS, normalize_metadata
from .artifact_capture import COMPONENT_PARAMETERS, RUNTIME_PARAMETERS, capture_constructor, constructor_value

_RESTORERS = {}
_ALIASES = {}
_PRETRAINED = {"GPT4TS", "MOMENT", "TimeLLM", "TSICL"}
_LLM_SOURCES = {
    "GPT2": "openai-community/gpt2",
    "BERT": "google-bert/bert-base-uncased",
    "LLaMA": "huggyllama/llama-7b",
}
_RUNTIME_ARGUMENTS = {"device", "verbose"}


def _builtin(task, name):
    if name in list_available_models(task).get(task, ()):
        return get_model_class(task, name)
    return None


def register_model_restorer(task, model_class, *, factory=None, aliases=()):
    """Register a model reconstruction rule from trusted local Python code.

    Parameters
    ----------
    task :
        A PyPOTS task name.
    model_class :
        The concrete BaseModel subclass. Its class name is the artifact name.
    factory :
        Optional callable accepting the same captured keyword arguments as
        the model constructor and returning an instance of model_class.
        A custom factory must validate its configuration and avoid external
        downloads. PyPOTS uses the model constructor when omitted.
    aliases :
        Former names of the same architecture, accepted within this task.
        Aliases do not translate constructor arguments or tensor keys.
    """
    from ..base import BaseModel

    if task not in TASKS or not isinstance(model_class, type) or not issubclass(model_class, BaseModel):
        raise ValueError("A supported task and a BaseModel subclass are required.")
    if factory is not None and not callable(factory):
        raise TypeError("A model factory must be callable.")
    name = model_class.__name__
    aliases = tuple(aliases)
    if (task, name) in _RESTORERS or (task, name) in _ALIASES or _builtin(task, name) is not None:
        raise ValueError(f"Model already registered: {task}/{name}.")
    for alias in aliases:
        if (
            not isinstance(alias, str)
            or not alias.isidentifier()
            or alias == name
            or (task, alias) in _RESTORERS
            or (task, alias) in _ALIASES
            or _builtin(task, alias) is not None
        ):
            raise ValueError(f"Invalid or already registered model alias: {alias!r}.")
    capture_constructor(model_class, registered=True)
    _RESTORERS[task, name] = (model_class, model_class if factory is None else factory)
    _ALIASES.update({(task, alias): name for alias in aliases})


def model_task(model_class):
    for (task, _), (registered, _) in _RESTORERS.items():
        if model_class is registered:
            return task
    parts = model_class.__module__.split(".")
    return parts[1] if len(parts) > 2 and parts[0] == "pypots" and parts[1] in TASKS else None


def resolve_restorer(task, name):
    """Resolve a known model identity without instantiating it."""
    if task not in TASKS or not isinstance(name, str):
        return None, None, False
    canonical = _ALIASES.get((task, name), name)
    if (task, canonical) in _RESTORERS:
        model_class, factory = _RESTORERS[task, canonical]
        return model_class, factory, True
    model_class = _builtin(task, canonical)
    return model_class, model_class, False


def restoration_limit(task, name, model_class, state_type, *, registered=False):
    if state_type != "full":
        return "external_or_incomplete_state"
    if registered:
        return None
    if name in _PRETRAINED:
        return "external_constructor"
    if (task, name) == ("classification", "TS2Vec"):
        return "non_tensor_classification_head"
    from ..base import BaseNNModel

    if not isinstance(model_class, type) or not issubclass(model_class, BaseNNModel):
        return "model_not_supported"
    return None


def pretrained_sources(model, core):
    """Describe known Hugging Face sources without collecting local paths."""
    name = type(model).__name__
    config = None
    if name == "GPT4TS":
        source = _LLM_SOURCES["GPT2"]
        config = getattr(core.backbone.gpt2, "config", None)
    elif name == "TimeLLM":
        source = _LLM_SOURCES.get(model.llm_model_type)
        config = getattr(core.backbone.llm_model, "config", None)
    elif name == "MOMENT":
        from ..nn.modules.moment import MOMENT_CHECKPOINTS, SUPPORTED_HUGGINGFACE_MODELS

        known = (*MOMENT_CHECKPOINTS, *SUPPORTED_HUGGINGFACE_MODELS)
        source = model.transformer_backbone if model.transformer_backbone in known else None
    else:
        return None
    revision = getattr(config, "_commit_hash", None)
    if not isinstance(revision, str) or not fullmatch(r"[0-9a-f]{40}", revision):
        revision = None
    return [{"source": "huggingface", "identifier": source, "revision": revision}] if source else None


def _signature_parameters(callable_object):
    return {
        name: parameter
        for name, parameter in signature(callable_object).parameters.items()
        if parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }


def _component(value, parameter, *, construct):
    from .. import optim
    from ..nn.modules import loss
    from ..optim import lr_scheduler

    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"name", "parameters", "supported"}:
        raise ValueError("Expected a registered component descriptor.")
    options = value["parameters"]
    name = value["name"]
    if value["supported"] is not True or not isinstance(options, dict) or not isinstance(name, str):
        raise ValueError("Unsupported component.")
    if parameter == "lr_scheduler":
        cls = getattr(lr_scheduler, name) if name in lr_scheduler.__all__ else None
    elif parameter in ("training_loss", "validation_metric"):
        cls = getattr(loss, name, None)
        if not isinstance(cls, type) or not issubclass(cls, loss.Criterion) or cls.__module__ != loss.__name__:
            cls = None
    else:
        cls = getattr(optim, name) if name in optim.__all__ else None
    if cls is None:
        raise ValueError(f"Unregistered component: {name}.")
    accepted = _signature_parameters(cls)
    if set(options) - accepted.keys():
        raise ValueError(f"Unrecognized component parameters for {name}.")
    signature(cls).bind(**options)
    kwargs = {
        key: _component(item, key, construct=construct) if key == "lr_scheduler" else constructor_value(key, item)
        for key, item in options.items()
    }
    return cls(**kwargs) if construct else None


def constructor_plan(model_class, config, *, registered=False, construct=False):
    """Validate captured keyword arguments without calling constructors by default."""
    accepted = _signature_parameters(model_class)
    missing = [
        name
        for name, parameter in accepted.items()
        if parameter.default is Parameter.empty and name not in config and name not in _RUNTIME_ARGUMENTS
    ]
    issues = [("REQUIRED_PARAMETER_MISSING", name, f"The current constructor requires '{name}'.") for name in missing]
    kwargs = {}
    for name, value in config.items():
        if name in RUNTIME_PARAMETERS:
            issues.append(
                ("UNSAFE_MODEL_PARAMETER", name, f"Set '{name}' through the local runtime, not the artifact.")
            )
        elif name not in accepted:
            issues.append(("UNKNOWN_MODEL_PARAMETER", name, f"The current constructor does not accept '{name}'."))
        else:
            try:
                if name in COMPONENT_PARAMETERS:
                    kwargs[name] = _component(value, name, construct=construct)
                else:
                    kwargs[name] = normalize_metadata(value) if registered else constructor_value(name, value)
            except (TypeError, ValueError) as error:
                issues.append(("INVALID_MODEL_PARAMETER", name, str(error)))
    return kwargs, issues
