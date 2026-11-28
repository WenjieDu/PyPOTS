"""Compile v1 forecasting and imputation specs from the block catalog without allocating modules."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from ..nn.blocks import _resolve, build_block, get_block, list_blocks
from ..nn.blocks.shapes import evaluate

_TASK_DIMS = {"forecasting": ("T", "F", "H", "K"), "imputation": ("T", "F")}
_SWAPPED_LAYOUTS = {"time-first": "channel-first", "channel-first": "time-first"}
_TASK_INPUTS = {"X": "X", "x": "X", "missing_mask": "missing_mask"}


def _check_keys(value, field, required=(), optional=()):
    if type(value) is not dict:
        raise ValueError(f"{field} must be an object")
    for key in value:
        if type(key) is not str or (key not in required and key not in optional):
            raise ValueError(f"{field} has unknown field {key!r}")
    for key in required:
        if key not in value:
            raise ValueError(f"{field} is missing field {key!r}")


def _positive_int(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _expression(value, dims, field):
    if type(value) is str:
        try:
            return evaluate(value, dims)
        except ValueError as error:
            raise ValueError(f"{field}: {error}") from error
    return value


def _reported_shape(shape):
    # Validate with B=1. Its multipliers describe folded per-sample axes.
    return ["B" if shape[0] == 1 else f"B * {shape[0]}", *shape[1:]]


def _mismatch(field, expected, actual, hint):
    return ValueError(f"{field} expected {expected}, actual {actual}. hint: {hint}")


def _bind_input(entry, incoming, layout, patched, dims, stage_dims, location, first_stage):
    name = entry["name"]
    expected_shapes = [item["shape"] for item in entry["inputs"]]
    inputs = [item["name"] for item in entry["inputs"]]
    input_names = [_TASK_INPUTS.get(key) for key in inputs] if first_stage else []
    actual_shapes = [incoming] * (len(inputs) if first_stage else 1)
    field = f"{location}. inputs"
    actual = [_reported_shape(shape) for shape in actual_shapes]
    if (first_stage and None in input_names) or (not first_stage and len(inputs) != 1):
        raise _mismatch(field, expected_shapes, actual, "only stage 0 can read X and missing_mask")
    required_layout = entry["layout"]
    if required_layout == "swap" and layout not in _SWAPPED_LAYOUTS:
        raise _mismatch(field, expected_shapes, actual, "use swap_axes on a rank-three time or channel series")
    if required_layout != "swap" and layout != required_layout:
        raise _mismatch(field, f"{required_layout} {expected_shapes}", f"{layout} {actual}", "insert swap_axes")

    scope = {**dims, "B": 1 if name == "patchtst_encoder" else incoming[0]}
    if "D" in stage_dims:
        scope["D"] = stage_dims["D"]
    for expected_shape, shape in zip(expected_shapes, actual_shapes, strict=True):
        if len(expected_shape) != len(shape):
            raise _mismatch(field, expected_shapes, actual, "use a block that accepts the previous stage's rank")
        for axis, size in zip(expected_shape, shape, strict=True):
            if axis in {"C", "D", "L", "P"}:
                scope.setdefault(axis, size)
    if name == "patchtst_encoder" and (not patched or incoming[0] != scope["D"]):
        raise _mismatch(
            field, expected_shapes, actual, "PatchTST encoder needs patches with exactly D channels per sample"
        )
    for expected_shape, shape in zip(expected_shapes, actual_shapes, strict=True):
        bound_shape = [evaluate(axis, scope) for axis in expected_shape]
        if bound_shape != shape:
            raise _mismatch(
                field, _reported_shape(bound_shape), _reported_shape(shape), "check dims and predecessor output"
            )
    return scope, input_names, actual


def _compile(spec):
    _check_keys(spec, "spec", required=("spec_version", "task", "dims", "stages"))
    if type(spec["spec_version"]) is not int or spec["spec_version"] != 1:
        raise ValueError("spec_version must be 1")
    task = spec["task"]
    if type(task) is not str or task not in _TASK_DIMS:
        raise ValueError(f"task must be one of {sorted(_TASK_DIMS)}")
    dims = spec["dims"]
    _check_keys(dims, "dims", required=_TASK_DIMS[task])
    for key in _TASK_DIMS[task]:
        _positive_int(dims[key], f"dims.{key}")
    if task == "forecasting" and dims["K"] > dims["F"]:
        raise ValueError("dims.K must be <= dims.F")
    if type(spec["stages"]) is not list or not spec["stages"]:
        raise ValueError("stages must be a nonempty array")

    incoming = [1, dims["T"], dims["F"]]
    layout, patched = "time-first", False
    report, plan = [], []
    for index, stage in enumerate(spec["stages"]):
        location = f"stage {index}"
        _check_keys(stage, location, required=("block",), optional=("params", "dims"))
        name = stage["block"]
        if type(name) is not str or not name:
            raise ValueError(f"{location}. block must be a nonempty name")
        location = f"{location} ({name})"
        try:
            entry = get_block(name)
        except KeyError as error:
            raise ValueError(f"{location}. block: {error.args[0]}") from error
        if task not in entry["tasks"]:
            raise ValueError(f"{location}. block does not support {task}")
        stage_dims = stage.get("dims", {})
        _check_keys(stage_dims, f"{location}. dims", optional=("D",))
        stage_dims = {
            key: _positive_int(_expression(value, dims, f"{location}. dims.{key}"), f"{location}. dims.{key}")
            for key, value in stage_dims.items()
        }
        params = stage.get("params", {})
        _check_keys(params, f"{location}. params", optional=(*entry["params"], *entry["derived_params"]))
        if params.keys() & entry["derived_params"].keys():
            derived = sorted(params.keys() & entry["derived_params"].keys())
            raise ValueError(f"{location}. params {derived} are derived")
        params = {
            key: _expression(value, dims, f"{location}. params.{key}")
            if entry["params"][key]["type"] in {"int", "float"}
            else value
            for key, value in params.items()
        }
        scope, input_names, inputs = _bind_input(
            entry, incoming, layout, patched, dims, stage_dims, location, index == 0
        )
        if "D" not in scope and "D" in entry["output"]["shape"]:
            raise ValueError(f"{location}. dims.D is required because the width cannot be inferred from inputs")
        try:
            resolved, incoming = _resolve(entry, scope, params)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{location}. params or constraint: {error}") from error
        if entry["layout"] == "swap":
            layout = _SWAPPED_LAYOUTS[layout]
        else:
            layout = entry["output"].get("layout", entry["layout"])
        if name == "patchtst_embedding":
            patched = True
        elif name == "patchtst_encoder":
            patched = False
        plan.append((name, scope, params))
        report.append(
            {
                "index": index,
                "block": name,
                "input_names": input_names or ["previous"],
                "input_shapes": inputs,
                "output_shape": _reported_shape(incoming),
                "resolved_params": resolved,
            }
        )

    expected = [1, dims["H"], dims["K"]] if task == "forecasting" else [1, dims["T"], dims["F"]]
    if incoming != expected or layout != "time-first" or patched:
        raise _mismatch(
            f"{location}. output",
            f"time-first {_reported_shape(expected)}",
            f"{layout} {_reported_shape(incoming)}",
            "finish with one time-first series per sample using swap_axes or the time and feature projections",
        )
    if all(name == "swap_axes" for name, _, _ in plan):
        raise ValueError(f"{location}. block chain needs at least one trainable stage")
    return report, plan


def validate_spec(spec: dict, *, count_params: bool = False) -> dict:
    """Return stage shapes, resolved parameters, and an optional parameter count.

    Invalid specs raise an error before any module is built. Counting allocates
    the blocks only after the entire spec has passed static validation.
    """
    stages, plan = _compile(spec)
    parameter_count = None
    if count_params:
        from torch import random

        with random.fork_rng(devices=[]):
            parameter_count = sum(
                parameter.numel()
                for name, dims, params in plan
                for parameter in build_block(name, dims, **params).parameters()
            )
    return {
        "valid": True,
        "spec_version": 1,
        "task": spec["task"],
        "dims": spec["dims"].copy(),
        "stages": stages,
        "parameter_count": parameter_count,
    }


def spec_json_schema(task: str = "forecasting") -> dict:
    """Return the JSON Schema for v1 specs of ``task`` (forecasting or imputation) and catalog parameters."""
    if task not in _TASK_DIMS:
        raise ValueError(f"task must be one of {sorted(_TASK_DIMS)}")
    natural = {"type": "integer", "minimum": 1}
    expression = {"type": "string", "minLength": 1}
    types = {"int": "integer", "float": "number", "bool": "boolean", "str": "string"}
    stages = []
    for summary in list_blocks(task):
        name = summary["name"]
        entry = get_block(name)
        properties, required = {}, []
        for key, spec in entry["params"].items():
            kind = spec["type"]
            literal = {"type": types[kind]}
            for source, target in (("min", "minimum"), ("max", "maximum"), ("choices", "enum")):
                if source in spec:
                    literal[target] = spec[source]
            definition = {"anyOf": [literal, expression.copy()]} if kind in {"int", "float"} else literal
            if "default" in spec:
                definition["default"] = spec["default"]
            else:
                required.append(key)
            properties[key] = definition
        stage_required = ["block", "params"] if required else ["block"]
        stage_dims = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"D": {"anyOf": [natural.copy(), expression.copy()]}},
        }
        if "D" in entry["output"]["shape"] and not any("D" in item["shape"] for item in entry["inputs"]):
            stage_required.append("dims")
            stage_dims["required"] = ["D"]
        stages.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": stage_required,
                "properties": {
                    "block": {"const": name},
                    "dims": stage_dims,
                    "params": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": required,
                        "properties": properties,
                    },
                },
            }
        )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"PyPOTS {task} composition v1",
        "type": "object",
        "additionalProperties": False,
        "required": ["spec_version", "task", "dims", "stages"],
        "properties": {
            "spec_version": {"const": 1},
            "task": {"const": task},
            "dims": {
                "type": "object",
                "additionalProperties": False,
                "required": list(_TASK_DIMS[task]),
                "properties": {key: natural.copy() for key in _TASK_DIMS[task]},
            },
            "stages": {"type": "array", "minItems": 1, "items": {"oneOf": stages}},
        },
    }
