"""Shared lock mutation vectors and the release archive's authenticated baseline."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import importlib.util
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
CORE_PATH = next(
    path
    for pattern in ("*/tsa_cli_core.py", "*/utils/tsa_cli_core.py", "src/*/core/tsa_cli_core.py")
    for path in ROOT.glob(pattern)
)
spec = importlib.util.spec_from_file_location("tsa_cli_core_for_release", CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
PACKAGE = CORE_PATH.parent
PAYLOAD = json.loads((HERE / "contract_vectors.json").read_bytes())["payloads"]["registry"]


def test_local_or_authenticated_release_baseline():
    """Never consult Git inside the archive: the release preflight resolves the approved tag before export."""
    release = os.environ.get("TSA_CONFORMANCE_RELEASE") == "1"
    if release:
        path = Path(os.environ["TSA_RELEASE_LOCKS"]).resolve(strict=True)
        assert path == ROOT.parent / "locks" / "preflight.json"
        entry = json.loads(path.read_bytes())["repositories"][ROOT.name]
        assert entry["baseline"]["mode"] in {"first-freeze", "tag"}
        assert entry["tree"] and entry["commit"]
        for source in (CORE_PATH, PACKAGE / "reasons.json", PACKAGE / "payloads.json"):
            assert (
                hashlib.sha256(source.read_bytes()).hexdigest() == entry["inputs"][source.relative_to(ROOT).as_posix()]
            )
    for name, check in (("reasons", core.lock_problems), ("payloads", core.payload_lock_problems)):
        registry = json.loads((PACKAGE / f"{name}.json").read_bytes())
        local = (PACKAGE / f"{name}.lock.json").read_bytes()
        if release:
            prior = (path.parent / f"{ROOT.name}.{name}.prior.json").read_bytes()
            assert hashlib.sha256(prior).hexdigest() == entry["prior_sha256"][name]
            assert local == prior, "local lock differs from authenticated baseline"
        else:
            prior = local
        assert check(registry, json.loads(prior)) == []


# One nested schema exercises every recursive check through *both* public lock checkers.
SCHEMA = {
    "type": "object",
    "properties": {
        "values": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "required": ["count"],
                "properties": {
                    "count": {"type": "integer", "unit": "rows", "minimum": 0, "maximum": 10, "nullable": True},
                    "code": {"type": "string", "pattern": "[a-z]+", "minLength": 1, "maxLength": 5},
                    "level": {"type": "string", "enum": ["a", "b"]},
                    "state": {"type": "string", "known": ["a", "b"]},
                    "raised": {"type": "boolean", "const": True},
                },
            },
        },
    },
}
REASON = {"form": "diagnostic", "category": "STATE", "details": SCHEMA}
PAYLOAD = deepcopy(PAYLOAD)
PAYLOAD["review_keys"]["limits"] = SCHEMA
PAYLOAD["commands"]["version"]["outcomes"]["ok"]["properties"]["limits"] = SCHEMA
REMOVE = object()


def mutate(doc, path, value):
    result = deepcopy(doc)
    *parts, key = path.split(".")
    node = result
    for part in parts:
        node = node[part]
    if value is REMOVE:
        del node[key]
    else:
        node[key] = value
    return result


VALUES = "properties.values."
ITEM = VALUES + "items."
FIELD = ITEM + "properties."
CHANGES = [
    (VALUES + "minItems", 2, "minItems narrowed"),
    (VALUES + "maxItems", 3, "maxItems narrowed"),
    (ITEM + "required", ["count", "code"], "a key became required"),
    (ITEM + "required", [], "a required key became optional"),
    (FIELD + "count.type", "number", "type changed"),
    (FIELD + "count.unit", "cells", "unit changed"),
    (FIELD + "count.nullable", False, "nullable changed"),
    (FIELD + "count.minimum", 1, "minimum narrowed"),
    (FIELD + "count.maximum", 9, "maximum narrowed"),
    (FIELD + "code.pattern", "[a-f]+", "pattern changed"),
    (FIELD + "code.minLength", 2, "minLength narrowed"),
    (FIELD + "code.maxLength", 4, "maxLength narrowed"),
    (FIELD + "level.enum", ["a", "b", "c"], "closed enum changed"),
    (FIELD + "level.enum", REMOVE, "closed enum removed"),
    (FIELD + "state.known", ["a"], "known values removed"),
    (FIELD + "raised.const", False, "const changed"),
    (FIELD + "code", REMOVE, "code: removed"),
    (FIELD + "hint", {"type": "number"}, None),
    (FIELD + "count.minimum", -1, None),
    (FIELD + "count.maximum", 12, None),
    (FIELD + "state.known", ["a", "b", "c"], None),
    (VALUES + "minItems", REMOVE, None),
]


@pytest.mark.parametrize("path,value,expected", CHANGES)
def test_nested_payload_review_and_reason_lock(path, value, expected):
    changed = mutate(SCHEMA, path, value)
    payload = deepcopy(PAYLOAD)
    payload["commands"]["version"]["outcomes"]["ok"]["properties"]["limits"] = changed
    payload["review_keys"]["limits"] = changed
    assert core.payload_problems(payload) == []
    issues = core.payload_lock_problems(payload, core.payload_lock_of(PAYLOAD))
    old = core.lock_of({"reasons": {"LIMIT_EXCEEDED": REASON}})
    problems = core.lock_problems({"reasons": {"LIMIT_EXCEEDED": {**REASON, "details": changed}}}, old)
    if expected is None:
        assert issues == problems == []
    else:
        assert len(issues) == 2 and len(problems) == 1
        for prefix in ("version.ok.limits.values", "review_keys.limits.values"):
            assert any(item.startswith(prefix) and item.endswith(expected) for item in issues), issues
        assert problems[0].startswith("LIMIT_EXCEEDED.details.values") and problems[0].endswith(expected)


@pytest.mark.parametrize(
    "path,value,expected",
    [
        ("origin", "pypots-cli", "origin changed"),
        ("generation", 2, "generation changed"),
        ("commands.version", REMOVE, "version: removed"),
        ("commands.data plan.object", "result", "data plan: object changed"),
        ("commands.data plan.outcomes.needs_input", REMOVE, "data plan.needs_input: removed"),
        ("commands.tune.alias_of", "data plan", "tune: alias_of changed"),
        ("review_keys.limits", REMOVE, "review_keys.limits: removed"),
        ("commands.show", {"alias_of": "version"}, None),
        ("review_keys.total", {"type": "number"}, None),
    ],
)
def test_contract_identity_and_additions(path, value, expected):
    changed = mutate(PAYLOAD, path, value)
    issues = core.payload_lock_problems(changed, core.payload_lock_of(PAYLOAD))
    assert issues == ([] if expected is None else [expected])


def test_shared_identity_and_expansion(monkeypatch):
    prior = core.payload_lock_of(PAYLOAD)
    path = "commands.data plan.outcomes.ok.properties.artifacts"
    same_shape = deepcopy(core.SHARED["artifacts"])
    monkeypatch.setitem(core.SHARED, "other", same_shape)
    for replacement in ({"shared": "other"}, same_shape):
        issues = core.payload_lock_problems(mutate(PAYLOAD, path, replacement), prior)
        assert issues == ["data plan.ok.artifacts: shared field artifacts replaced"]
    # A changed definition must be detected even when every use still says "artifacts".
    monkeypatch.setitem(core.SHARED, "artifacts", mutate(same_shape, "items.properties.bytes.unit", "bits"))
    assert core.payload_lock_problems(PAYLOAD, prior) == [
        "data plan.ok.artifacts[].bytes: unit changed",
        "data plan.error.artifacts[].bytes: unit changed",
    ]


@pytest.mark.parametrize(
    "path,value,expected",
    [
        ("LIMIT_EXCEEDED", REMOVE, "removed or renamed"),
        ("LIMIT_EXCEEDED.form", "question", "form changed"),
        ("LIMIT_EXCEEDED.category", "INPUT", "category changed"),
        ("LIMIT_EXCEEDED.definition", "Clearer wording.", None),
        ("LIMIT_EXCEEDED.retired", True, None),
        ("FILE_MISSING", REASON, None),
    ],
)
def test_reason_compatibility(path, value, expected):
    reasons = {"LIMIT_EXCEEDED": REASON}
    prior = core.lock_of({"reasons": reasons})
    current = {"reasons": mutate(reasons, path, value)}
    issues = core.lock_problems(current, prior)
    assert issues == ([] if expected is None else [f"LIMIT_EXCEEDED: {expected}"])
    if path == "LIMIT_EXCEEDED.retired":
        assert core.lock_problems({"reasons": reasons}, core.lock_of(current)) == ["LIMIT_EXCEEDED: unretired"]


@pytest.mark.parametrize(
    "before,after,expected",
    [
        ({"const": None}, {}, "const changed"),
        ({}, {"const": None}, "const changed"),
        ({"const": False}, {"const": 0}, "const changed"),
        ({"const": {"x": [1]}}, {"const": {"x": [True]}}, "const changed"),
        ({"enum": [0, 1]}, {"enum": [False, True]}, "closed enum changed"),
        ({"enum": [{"x": [True]}]}, {"enum": [{"x": [1]}]}, "closed enum changed"),
        ({"enum": [1, {"x": [False]}]}, {"enum": [{"x": [False]}, 1.0]}, None),
    ],
)
def test_reason_json_contracts_preserve_json_value_identity(before, after, expected):
    # Valid JSON Schema enums and constants are not limited to hashable Python primitives.
    def registry(schema):
        details = {"type": "object", "properties": {"flag": schema}}
        return {"reasons": {"LIMIT_EXCEEDED": {**REASON, "details": details}}}

    issues = core.lock_problems(registry(after), core.lock_of(registry(before)))
    assert issues == ([] if expected is None else [f"LIMIT_EXCEEDED.details.flag: {expected}"])
