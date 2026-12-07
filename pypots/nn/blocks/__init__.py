"""Query, validate, and build composable PyPOTS blocks."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import math
import re
from copy import deepcopy
from difflib import get_close_matches
from importlib import import_module
from typing import TYPE_CHECKING

from .catalog import CATALOG
from .shapes import evaluate

if TYPE_CHECKING:
    from torch import nn

__all__ = ["build_block", "get_block", "infer_output_shape", "list_blocks", "validate_catalog"]

_BLOCKS = {entry["name"]: entry for entry in CATALOG}
_PARAM_TYPES = {"int": (int,), "float": (float, int), "bool": (bool,), "str": (str,)}
_ENTRY_FIELDS = {
    "name",
    "target",
    "summary",
    "layout",
    "mixes_channels",
    "tasks",
    "params",
    "derived_params",
    "constraints",
    "inputs",
    "call_kwargs",
    "output",
    "notes",
    "test_dims",
    "test_params",
}
_TASKS = {"forecasting", "imputation", "classification", "clustering", "anomaly_detection", "representation"}


_LAYOUTS = (
    "time-first",
    "channel-first",
    "patch-encoded",
    "patch-major",
    "segmented",
    "vector",
    "heads-time-first",
    "heads-first",
    "head-channels-first",
)


def _get_entry(name):
    if isinstance(name, str) and name in _BLOCKS:
        return _BLOCKS[name]
    suggestions = get_close_matches(name, _BLOCKS) if isinstance(name, str) else []
    error = KeyError(f"Unknown block {name!r}. Available matches: {', '.join(suggestions or sorted(_BLOCKS))}")
    error.category = "INPUT"
    raise error


def list_blocks(task: str | None = None) -> list[dict]:
    """List block names, summaries, and applicable tasks."""
    return [
        {"name": entry["name"], "summary": entry["summary"], "tasks": entry["tasks"].copy()}
        for entry in CATALOG
        if task is None or task in entry["tasks"]
    ]


def get_block(name: str) -> dict:
    """Return a copy of one full block contract."""
    return deepcopy(_get_entry(name))


def _parameter_value(name, value, spec):
    if type(value) not in _PARAM_TYPES[spec["type"]]:
        raise ValueError(f"parameter {name!r} must be {spec['type']}")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"parameter {name!r} must be finite")
    if "min" in spec and value < spec["min"]:
        raise ValueError(f"parameter {name!r} must be >= {spec['min']}")
    if "max" in spec and value > spec["max"]:
        raise ValueError(f"parameter {name!r} must be <= {spec['max']}")
    if "choices" in spec and value not in spec["choices"]:
        raise ValueError(f"parameter {name!r} must be one of {spec['choices']}")
    return value


def _shape(spec, scope):
    if not isinstance(spec, list) or not spec:
        raise ValueError("expected a nonempty list of shape dimensions")
    axes = [evaluate(axis, scope) for axis in spec]
    if any(axis < 1 for axis in axes):
        raise ValueError(f"shape {spec!r} resolved to nonpositive dimensions {axes}")
    return axes


def _resolve(entry, dims, params, *, supplied=True):
    if not isinstance(params, dict):
        error = TypeError(f"{entry['name']}: params must be a dictionary")
        error.category = "INPUT" if supplied else "INTERNAL"
        raise error
    try:
        if not isinstance(dims, dict) or any(
            not isinstance(key, str) or not key.isidentifier() or type(value) is not int or value < 1
            for key, value in dims.items()
        ):
            raise ValueError("dims must map dimension names to positive integers")
        specs, derived = entry["params"], entry["derived_params"]
        if dims.keys() & (specs.keys() | derived.keys()):
            raise ValueError("dimension names must not shadow constructor parameters")
        for name in params:
            if name in derived:
                raise ValueError(f"parameter {name!r} is derived and cannot be set")
            if name not in specs:
                raise ValueError(f"unknown parameter {name!r}")

        constructor = {}
        for name, spec in specs.items():
            if name not in params and "default" not in spec:
                raise ValueError(f"required parameter {name!r} is missing")
            constructor[name] = _parameter_value(name, params.get(name, spec.get("default")), spec)

        # Boolean switches contribute 0 or 1 to integer constraints.
        scope = {**dims, **{key: int(value) if type(value) is bool else value for key, value in constructor.items()}}
        for name, expression in derived.items():
            constructor[name] = scope[name] = evaluate(expression, scope)
        for constraint in entry["constraints"]:
            if not evaluate(constraint, scope, constraint=True):
                raise ValueError(f"constraint {constraint!r} failed")
        for item in entry["inputs"]:
            _shape(item["shape"], scope)
        if "ports" in entry["output"]:
            return constructor, {port: _shape(spec["shape"], scope) for port, spec in entry["output"]["ports"].items()}
        return constructor, _shape(entry["output"]["shape"], scope)
    except ValueError as error:
        raise ValueError(f"{entry['name']}: {error}") from error


def infer_output_shape(name: str, dims: dict[str, int], params: dict) -> list[int] | dict[str, list[int]]:
    """Validate a block's settings and resolve its output shape (a dict per named port) without loading Torch."""
    return _resolve(_get_entry(name), dims, params)[1]


def build_block(name: str, dims: dict[str, int], **params) -> "nn.Module":
    """Build the named block after validating its dimensions and parameters."""
    entry = _get_entry(name)
    constructor, _ = _resolve(entry, dims, params)
    module, target = entry["target"].split(":")
    block_type = getattr(import_module(module), target)
    factory = getattr(block_type, entry["factory"]) if "factory" in entry else block_type
    block = factory(**constructor)

    from .ops import _BlockAdapter

    output = entry["output"]
    select = tuple(spec["select"] for spec in output["ports"].values()) if "ports" in output else output["select"]
    return _BlockAdapter(block, [item["name"] for item in entry["inputs"]], entry["call_kwargs"], select)


def validate_catalog() -> None:
    """Check the published schema and resolve every contract's test case."""
    try:
        json.dumps(CATALOG, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Catalog must contain finite JSON-compatible data") from error
    names = set()
    for entry in CATALOG:
        if not isinstance(entry, dict) or entry.keys() - {"factory", "mask_role", "wraps"} != _ENTRY_FIELDS:
            raise ValueError("Invalid block entry fields")
        name = entry["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name) or name in names:
            raise ValueError(f"Invalid or duplicate block name {name!r}")
        names.add(name)
        if not isinstance(entry["target"], str) or not re.fullmatch(
            r"pypots\.nn\.(?:modules(?:\.[a-zA-Z_]\w*)+|blocks\.ops):[a-zA-Z_]\w*", entry["target"]
        ):
            raise ValueError(f"{name}: invalid target import path")
        if "factory" in entry:
            factory = entry["factory"]
            if not isinstance(factory, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", factory):
                raise ValueError(f"{name}: invalid factory name")
        if entry["layout"] not in (*_LAYOUTS, "swap", "any"):
            raise ValueError(f"{name}: invalid input layout")
        wraps = entry.get("wraps", [])
        if not isinstance(wraps, list) or not all(isinstance(key, str) and key.count(".") == 1 for key in wraps):
            raise ValueError(f"{name}: wraps must list package.Class names")
        if entry.get("mask_role", "features") not in ("features", "statistics"):
            raise ValueError(f"{name}: mask_role must be 'features' or 'statistics'")
        if type(entry["mixes_channels"]) is not bool:
            raise ValueError(f"{name}: mixes_channels must be a boolean")
        if any(not isinstance(entry[key], str) or not entry[key].strip() for key in ("summary", "notes")):
            raise ValueError(f"{name}: expected a summary and notes")
        tasks = entry["tasks"]
        if (
            not isinstance(tasks, list)
            or not tasks
            or any(not isinstance(task, str) or task not in _TASKS for task in tasks)
        ):
            raise ValueError(f"{name}: invalid task list")
        params, derived = entry["params"], entry["derived_params"]
        for field in (params, derived, entry["call_kwargs"]):
            if not isinstance(field, dict) or any(not isinstance(key, str) or not key.isidentifier() for key in field):
                raise ValueError(f"{name}: invalid parameter names")
        if params.keys() & derived.keys():
            raise ValueError(f"{name}: user and derived parameters overlap")
        for key, spec in params.items():
            if not isinstance(spec, dict) or spec.keys() - {"type", "default", "min", "max", "choices"}:
                raise ValueError(f"{name}: invalid schema for parameter {key!r}")
            kind = spec.get("type")
            if not isinstance(kind, str) or kind not in _PARAM_TYPES:
                raise ValueError(f"{name}: invalid schema for parameter {key!r}")
            for bound in ("min", "max"):
                if bound in spec and (kind not in ("int", "float") or type(spec[bound]) not in _PARAM_TYPES[kind]):
                    raise ValueError(f"{name}: invalid {bound} for parameter {key!r}")
            if "min" in spec and "max" in spec and spec["min"] > spec["max"]:
                raise ValueError(f"{name}: invalid bounds for parameter {key!r}")
            if "choices" in spec and (
                not isinstance(spec["choices"], list)
                or not spec["choices"]
                or any(type(value) not in _PARAM_TYPES[kind] for value in spec["choices"])
            ):
                raise ValueError(f"{name}: invalid choices for parameter {key!r}")
            if "default" in spec:
                _parameter_value(key, spec["default"], spec)
        constraints = entry["constraints"]
        if not isinstance(constraints, list) or any(not isinstance(expression, str) for expression in constraints):
            raise ValueError(f"{name}: expected a list of constraint expressions")
        inputs, output = entry["inputs"], entry["output"]
        if (
            not isinstance(inputs, list)
            or not inputs
            or any(
                not isinstance(item, dict)
                or item.keys() != {"name", "shape"}
                or not isinstance(item["name"], str)
                or not item["name"].isidentifier()
                for item in inputs
            )
        ):
            raise ValueError(f"{name}: invalid inputs")
        if len({item["name"] for item in inputs}) != len(inputs):
            raise ValueError(f"{name}: duplicate input names")
        ports = output.get("ports") if isinstance(output, dict) and output.keys() == {"ports"} else None
        if ports is not None:
            if (
                not isinstance(ports, dict)
                or len(ports) < 2
                or not all(isinstance(port, str) and port.isidentifier() for port in ports)
            ):
                raise ValueError(f"{name}: output ports need two or more identifier names")
            specs = list(ports.values())
        else:
            specs = [output]
        for spec in specs:
            if not isinstance(spec, dict) or spec.keys() - {"layout"} != {"shape", "select"}:
                raise ValueError(f"{name}: invalid output")
            if "layout" in spec and (spec["layout"] not in _LAYOUTS or entry["layout"] in ("swap", "any")):
                raise ValueError(f"{name}: invalid output layout")
            select = spec["select"]
            if (select is not None or ports is not None) and (type(select) is not int or select < 0):
                raise ValueError(f"{name}: invalid output selection")
        _resolve(entry, entry["test_dims"], entry["test_params"], supplied=False)
