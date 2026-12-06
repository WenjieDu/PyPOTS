"""Check this package's reason registry, its lock, and the reasons its code reports.

This file is identical in AI4TS, PyPOTS and AgenticTSA.
"""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
CORE_PATH = next(
    path
    for pattern in ("*/tsa_cli_core.py", "*/utils/tsa_cli_core.py", "src/*/core/tsa_cli_core.py")
    for path in ROOT.glob(pattern)
)
PACKAGE = next(path for path in CORE_PATH.parents if not (path.parent / "__init__.py").is_file())
REGISTRY = json.loads((CORE_PATH.parent / "reasons.json").read_text(encoding="utf-8"))
LOCK = json.loads((CORE_PATH.parent / "reasons.lock.json").read_text(encoding="utf-8"))

spec = importlib.util.spec_from_file_location("tsa_cli_core_for_reasons", CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def reported_reasons():
    """Literal reasons in the package: reason="X", {"reason": "X"}, and the first reason literal of the question
    builders question(origin, "X", ...), ask("X", ...) and require(plan, "X", ...), including either branch of a
    conditional expression."""
    found = {}
    for path in PACKAGE.rglob("*.py"):
        if path == CORE_PATH:
            continue
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            values = []
            if isinstance(node, ast.Call):
                values += [item.value for item in node.keywords if item.arg == "reason"]
                name = getattr(node.func, "attr", getattr(node.func, "id", None))
                if name in ("question", "ask", "require"):
                    for argument in node.args:
                        branches = [argument.body, argument.orelse] if isinstance(argument, ast.IfExp) else [argument]
                        literals = [item for item in branches if isinstance(item, ast.Constant)]
                        if literals and all(isinstance(item.value, str) and core.REASON.fullmatch(item.value)
                                            for item in literals):  # fmt: skip
                            values += literals
                            break
            elif isinstance(node, ast.Dict):
                values += [
                    v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and k.value == "reason"
                ]
            for value in values:
                if (
                    isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                    and core.REASON.fullmatch(value.value)
                ):
                    found.setdefault(value.value, f"{path.relative_to(ROOT)}:{node.lineno}")
    return found


def test_registry_is_well_formed():
    assert core.registry_problems(REGISTRY) == []


def test_registry_keeps_the_released_shapes():
    assert core.lock_problems(REGISTRY, LOCK) == []


def test_the_registry_dialect_is_checked():
    assert core.registry_problems(
        {
            "reasons": {
                "LIMIT_EXCEEDED": {
                    "form": "diagnostic",
                    "category": "STATE",
                    "definition": "A limit.",
                    "details": {
                        "type": "object",
                        "properties": {
                            "limit": {"type": "string", "enum": ["a"], "known": ["a"]},
                            "unit": {"type": "string", "format": "email"},
                        },
                    },
                }
            }
        }
    ) == [
        "LIMIT_EXCEEDED.details.limit: an enum is either closed (enum) or open (known)",
        "LIMIT_EXCEEDED.details.unit: unsupported keyword format",
    ]


def test_details_schemas_are_json_schemas():
    jsonschema = pytest.importorskip("jsonschema")
    for entry in REGISTRY["reasons"].values():
        jsonschema.Draft202012Validator.check_schema(entry.get("details", {}))


def test_reported_reasons_are_registered():
    known = set(REGISTRY["reasons"]) | set(core.CORE_REASONS)
    missing = {name: where for name, where in reported_reasons().items() if name not in known}
    assert not missing, missing


def test_reason_names_follow_the_form():
    assert core.reason_form_problem("PLAN_NOT_READY") is None
    assert core.reason_form_problem("ARTIFACT_DIGEST_MISSING") is None
    assert core.reason_form_problem("TEST_DATA_ALREADY_USED") is None
    assert core.reason_form_problem("PLAN_BAD") is not None
    assert core.reason_form_problem("PLAN_BAD", {"PLAN_BAD": "justified"}) is None
    assert core.reason_form_problem("plan_missing") is not None


def test_lock_check_allows_additions_only():
    base = {
        "form": "diagnostic",
        "category": "STATE",
        "details": {
            "type": "object",
            "required": ["limit"],
            "properties": {
                "limit": {"type": "string", "known": ["rows"]},
                "unit": {"type": "string", "enum": ["bytes", "cells"]},
            },
        },
    }
    lock = core.lock_of({"reasons": {"LIMIT_EXCEEDED": base}})
    allowed = json.loads(json.dumps(base))
    allowed["details"]["properties"]["limit"]["known"].append("cells")
    allowed["details"]["properties"]["measured"] = {"type": "integer"}
    allowed["retired"] = True
    assert core.lock_problems({"reasons": {"LIMIT_EXCEEDED": allowed, "PLAN_MISSING": base}}, lock) == []
    breaking = {
        "removed": {},
        "recategorized": {"LIMIT_EXCEEDED": {**base, "category": "INPUT"}},
        "closed enum extended": {
            "LIMIT_EXCEEDED": json.loads(json.dumps(base).replace('"cells"]', '"cells", "rows"]'))
        },
        "key required": {"LIMIT_EXCEEDED": json.loads(json.dumps(base).replace('["limit"]', '["limit", "unit"]'))},
        "key no longer required": {"LIMIT_EXCEEDED": json.loads(json.dumps(base).replace('["limit"]', "[]"))},
        "type changed": {
            "LIMIT_EXCEEDED": json.loads(
                json.dumps(base).replace('"type": "string", "known"', '"type": "integer", "known"')
            )
        },
        "known value removed": {"LIMIT_EXCEEDED": json.loads(json.dumps(base).replace('["rows"]', "[]"))},
        "open enum closed": {
            "LIMIT_EXCEEDED": json.loads(json.dumps(base).replace('"known": ["rows"]', '"enum": ["rows"]'))
        },
        "closed enum added": {
            "LIMIT_EXCEEDED": {
                **base,
                "details": {
                    **base["details"],
                    "properties": {**base["details"]["properties"], "limit": {"type": "string", "enum": ["rows"]}},
                },
            }
        },
        "length narrowed": {
            "LIMIT_EXCEEDED": json.loads(json.dumps(base).replace('"known"', '"maxLength": 1, "known"'))
        },
        "items narrowed": {
            "LIMIT_EXCEEDED": json.loads(
                json.dumps(base).replace('"enum": ["bytes", "cells"]', '"enum": ["bytes", "cells"], "maxItems": 2')
            )
        },
    }
    for case, reasons in breaking.items():
        assert core.lock_problems({"reasons": reasons}, lock), case
    retired = core.lock_of({"reasons": {"LIMIT_EXCEEDED": {**base, "retired": True}}})
    assert core.lock_problems({"reasons": {"LIMIT_EXCEEDED": base}}, retired) == ["LIMIT_EXCEEDED: unretired"]
