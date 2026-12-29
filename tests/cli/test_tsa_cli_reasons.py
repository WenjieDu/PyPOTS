"""Check this package's reason registry, its lock, and the reasons its code reports.

This file is identical in AI4TS, PyPOTS and AgenticTSA.
"""

import ast
import importlib.util
import json
from pathlib import Path

import click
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
                if name in ("question", "ask", "require", "refusal", "registered_error", "reason_fields"):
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
            "origin": "test-cli",
            "reasons": {
                "LIMIT_EXCEEDED": {
                    "origin": "test-cli",
                    "groups": ["resource_bounds"],
                    "protects": "The operation stays within its budget.",
                    "fix_variants": {},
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
            },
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


def _entry(*, category="STATE", groups=("lifecycle_confirmation",), variants=None, **extra):
    return {
        "origin": REGISTRY["origin"],
        "form": "diagnostic",
        "category": category,
        "definition": "The output is already present.",
        "groups": list(groups),
        "protects": "The existing output remains unchanged.",
        "details": {"type": "object", "properties": {"path": {"type": "string", "maxLength": 64}}},
        "fix_variants": variants if variants is not None else {},
        **extra,
    }


def test_recovery_registry_lint_rejects_unselectable_shape():
    """The registry declares metadata, not a new wire field or a default recovery."""
    entry = _entry(
        variants={
            "fresh": {
                "when": "a new local output is requested",
                "requires_approval": False,
                "fix": "Choose another --output instead of {path}.",
            }
        }
    )
    registry = {"origin": REGISTRY["origin"], "reasons": {"OUTPUT_OCCUPIED": entry}}
    assert not core.registry_problems(registry)
    changes = [
        ({"groups": []}, "groups"),
        ({"groups": ["invented"]}, "groups"),
        ({"groups": ["dependence", "dependence"]}, "groups"),
        ({"protects": ""}, "protects"),
        ({"protects": "é" * 129}, "protects"),
        ({"origin": "other"}, "origin"),
        ({"fix_variants": []}, "fix_variants"),
        ({"category": "INTERNAL"}, "INTERNAL"),
    ]
    for change, label in changes:
        problems = core.registry_problems(
            {"origin": REGISTRY["origin"], "reasons": {"OUTPUT_OCCUPIED": {**entry, **change}}}
        )
        assert any(label in problem for problem in problems), problems
    for change, label in [
        ({"when": ""}, "context"),
        ({"requires_approval": 0}, "boolean"),
        ({"fix": "x" * 257}, "bounded"),
        ({"fix": "Unknown {field}."}, "undeclared"),
        ({"fix": "Attribute {path.name}."}, "invalid template"),
        ({"steps": [{"argv": ["tool", "run"], "requires_approval": True}]}, "step approval"),
        ({"steps": [{"argv": ["tool", "run", "{unknown}"], "requires_approval": False}]}, "undeclared"),
    ]:
        variants = {"fresh": {**entry["fix_variants"]["fresh"], **change}}
        problems = core.registry_problems(
            {"origin": REGISTRY["origin"], "reasons": {"OUTPUT_OCCUPIED": {**entry, "fix_variants": variants}}}
        )
        assert any(label in problem for problem in problems), problems


def test_reserved_reason_recovery_metadata():
    for name, entry in core.CORE_REASONS.items():
        assert not core._recovery_problems(name, entry)


def assert_produced(document, registry, reason, variant, *, details=None, wrapped=False):
    """Assert a real producing case, including the original origin, category and exact recovery.

    Call with the full CLI response, or with a diagnostic from a public Python call
    when a CLI cannot reach the condition. The test chooses the variant before execution.
    """
    origin = registry["origin"]
    entry = registry["reasons"].get(reason, core.CORE_REASONS.get(reason))
    assert entry is not None
    entries = document.get("questions" if entry["form"] == "question" else "diagnostics", [document])
    if wrapped:
        entry_matches = [
            (item, item.get("cause", {}))
            for item in entries
            if item.get("cause", {}).get("origin") == origin and item.get("cause", {}).get("reason") == reason
        ]
        assert len(entry_matches) == 1, entries
        outer, actual = entry_matches[0]
        assert outer["origin"] != origin
        if actual["category"] == "USAGE":
            assert (outer["category"], outer["reason"]) == ("INTERNAL", "CHILD_INVOCATION_INVALID")
            assert "fix" not in outer and "fix_commands" not in outer
        else:
            assert "reason" not in outer and "protects" not in outer
            assert outer["category"] == actual["category"]
            if "fix" in outer or "fix_commands" in outer:
                assert type(outer["requires_approval"]) is bool
                if actual.get("requires_approval", True):
                    assert outer["requires_approval"] is True
    else:
        matches = [item for item in entries if item.get("origin") == origin and item.get("reason") == reason]
        assert len(matches) == 1, entries
        actual = matches[0]
    values = actual.get("details", {})
    if details is not None:
        assert values == details
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(entry["details"]).validate(values)
    assert set(values) <= set(entry["details"].get("properties", {}))
    assert len(core.encode(values).encode("utf-8")) <= core.MAX_DETAILS_BYTES
    assert_detail_bounds(values)
    if entry["form"] == "diagnostic":
        expected = core.reason_fields(registry, reason, variant=variant, details=values)
        for key in ("origin", "reason", "category", "protects", "fix", "requires_approval", "fix_commands"):
            assert actual.get(key) == expected.get(key), (key, actual, expected)
        assert "variant" not in actual and "variant" not in values
    else:
        assert variant is None
        assert actual["question"].endswith("?")
        assert actual["why"]
    return actual


def assert_detail_bounds(values):
    """No list loses its full count, including nested details."""
    if isinstance(values, dict):
        for key, value in values.items():
            if isinstance(value, list):
                assert len(value) <= 20
                total = values.get(key + "_total")
                assert type(total) is int and total >= len(value)
            assert_detail_bounds(value)
    elif isinstance(values, list):
        for value in values:
            assert_detail_bounds(value)


def assert_producing_coverage(registry, cases, groups):
    """Check a producing-case matrix for a migrated group (all groups at release).

    Cases are (reason, variant) pairs of actual CLI/library tests, not fabricated
    envelopes. A reason without fixes has a None case; a question has a None case.
    """
    expected = {
        (name, variant)
        for name, entry in registry["reasons"].items()
        if not entry.get("retired") and set(groups).intersection(entry["groups"])
        for variant in (entry["fix_variants"] or {None: None})
    }
    present = set(cases)
    assert present == expected, {"missing": sorted(expected - present), "unexpected": sorted(present - expected)}


def test_registered_refusal_preserves_python_and_wraps_by_origin():
    entry = _entry(
        variants={
            "fresh": {
                "when": "the destination is occupied",
                "requires_approval": False,
                "fix": "Choose another --output instead of {path}.",
                "steps": [{"argv": ["test-cli", "run", "--output", "{path}"], "requires_approval": False}],
            }
        }
    )
    registry = {"origin": REGISTRY["origin"], "reasons": {"OUTPUT_OCCUPIED": entry}}
    exc = FileExistsError("original saved string")
    result = core.registered_error(
        exc, registry, "OUTPUT_OCCUPIED", variant="fresh", details={"path": "output"}, message="The output exists."
    )
    assert result is exc and type(exc) is FileExistsError and str(exc) == "original saved string"
    diagnostic = core.from_error(exc, REGISTRY["origin"])
    assert diagnostic["message"] == "The output exists."
    assert_produced(diagnostic, registry, "OUTPUT_OCCUPIED", "fresh", details={"path": "output"})
    wrapper = core.from_error(exc, "other-tool")
    assert_produced(wrapper, registry, "OUTPUT_OCCUPIED", "fresh", wrapped=True)
    assert "fix" not in wrapper
    with pytest.raises(KeyError):
        core.registered_error(exc, registry, "OUTPUT_OCCUPIED", variant="unknown")
    with pytest.raises(ValueError, match="Undeclared"):
        core.reason_fields(registry, "OUTPUT_OCCUPIED", details={"unexpected": "x"})


def _reason_in_call(node, known):
    """A reason-bearing raise has a registered literal or an explicit producer helper."""
    if not isinstance(node, ast.Call):
        return False
    kind = getattr(node.func, "attr", getattr(node.func, "id", None))
    if kind == "UpstreamError":
        return True
    candidates = [item.value for item in node.keywords if item.arg == "reason"]
    if kind == "refusal":
        candidates += node.args[1:2]
    elif kind == "registered_error":
        candidates += node.args[2:3]
    for candidate in candidates:
        branches = [candidate.body, candidate.orelse] if isinstance(candidate, ast.IfExp) else [candidate]
        if all(isinstance(branch, ast.Constant) and branch.value in known for branch in branches):
            return True
    return False


def coverage_problems(
    source, known, *, required_lines=(), state_defaults=("WorkspaceError", "FileExistsError"), all_state=False
):
    """AST guard for selected in-scope raises and, at the release gate, every explicit STATE raise.

    Required lines identify validity and reader conditions independent of exception type.
    Re-raises and typed upstream wrappers do not create a new reason. Dynamic producer
    paths additionally need producing tests; a generic exception type is not evidence.
    """
    required = set(required_lines)
    seen = set()
    problems = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Raise):
            continue
        seen.add(node.lineno)
        call = node.exc
        if isinstance(call, ast.Call):
            kind = getattr(call.func, "attr", getattr(call.func, "id", None))
            category = next((kw.value for kw in call.keywords if kw.arg == "category"), None)
            state = (
                isinstance(category, ast.Constant)
                and category.value == "STATE"
                or category is None
                and kind in state_defaults
            )
        else:
            state = False
        if node.lineno not in required and not (all_state and state):
            continue
        if call is None or _reason_in_call(call, known):
            continue
        problems.append(f"line {node.lineno}: refusal has no registered reason")
    problems.extend(f"line {line}: expected refusal is absent" for line in sorted(required - seen))
    return problems


def test_coverage_guard_rejects_untyped_state_and_validity_refusals():
    known = {"OUTPUT_OCCUPIED"}
    source = 'raise FileExistsError("occupied")\nraise ValueError("invalid reader content")\nraise refusal(FileExistsError("occupied"), "OUTPUT_OCCUPIED", variant="fresh")\nraise WorkspaceError("missing", reason="UNREGISTERED")\nraise UpstreamError(diagnostics, questions)\nraise\n'
    assert coverage_problems(source, known, required_lines=(2, 5, 6), all_state=True) == [
        "line 1: refusal has no registered reason",
        "line 2: refusal has no registered reason",
        "line 4: refusal has no registered reason",
    ]
    assert coverage_problems(source, known, required_lines=(3, 7)) == ["line 7: expected refusal is absent"]


def command_reference_problems(argv, roots, *, supplied=()):
    """Check actual argv against live Click command paths, options and arity without running callbacks."""
    if not argv or argv[0] not in roots:
        return ["unknown executable"]
    command = roots[argv[0]]
    context = click.Context(command, info_name=argv[0], **command.context_settings)
    tokens = list(argv[1:])
    positional = []
    while tokens:
        token = tokens.pop(0)
        if token == "--":
            positional.extend(tokens)
            break
        if token.startswith("-") and token != "-":
            flag, equals, _ = token.partition("=")
            option = next(
                (
                    opt
                    for opt in command.get_params(context)
                    if isinstance(opt, click.Option) and flag in (*opt.opts, *opt.secondary_opts)
                ),
                None,
            )
            if option is None:
                return [f"{context.command_path}: unknown option {flag}"]
            arity = 0 if option.is_flag or option.count else option.nargs
            if equals:
                if not arity:
                    return [f"{context.command_path}: {flag} does not take a value"]
                arity -= 1
            if arity > len(tokens) or any(part.startswith("--") for part in tokens[:arity]):
                return [f"{context.command_path}: {flag} is missing a value"]
            del tokens[:arity]
        elif isinstance(command, click.Group):
            child = command.get_command(context, token)
            if child is None:
                return [f"{context.command_path}: unknown subcommand {token}"]
            command = child
            context = click.Context(command, info_name=token, parent=context, **command.context_settings)
        else:
            positional.append(token)
    if isinstance(command, click.Group) and not command.invoke_without_command:
        return [f"{context.command_path}: missing command"]
    arguments = [param for param in command.get_params(context) if isinstance(param, click.Argument)]
    minimum = sum(param.nargs if param.nargs > 0 else 1 for param in arguments if param.required)
    maximum = None if any(param.nargs < 0 for param in arguments) else sum(param.nargs for param in arguments)
    if len(positional) < minimum or maximum is not None and len(positional) > maximum:
        return [f"{context.command_path}: wrong positional arity"]
    for flag in supplied:
        if not any(
            isinstance(param, click.Option) and flag in param.opts and not param.is_flag for param in command.params
        ):
            return [f"{context.command_path}: unknown answer option {flag}"]
    return []


def fix_reference_problems(document, roots):
    """Walk diagnostics (including causes), continuations and every answer action."""
    problems = []

    def check(argv, supplied=()):
        problems.extend(command_reference_problems(argv, roots, supplied=supplied))

    def diag(item):
        for step in item.get("fix_commands", ()):
            check(step["argv"])
        if "cause" in item:
            diag(item["cause"])

    for item in document.get("diagnostics", ()):
        diag(item)
    for item in document.get("next_steps", ()):
        check(item["argv"])
    for question in document.get("questions", ()):
        reply = question.get("answer", {})
        base = reply.get("argv")
        if base is not None:
            check(base, (reply["option"],) if reply.get("form") == "supply" else ())
        if "then" in reply:
            check(reply["then"])
        for choice in question.get("choices", ()):
            argv = choice.get("argv")
            if "args" in choice and base is not None:
                argv = [*base, *choice["args"]]
            if argv is not None:
                supply = choice.get("supply")
                check(argv, (supply["option"],) if supply else ())
            if "then" in choice:
                check(choice["then"])
    return problems


def test_fix_reference_guard_checks_path_option_and_arity():
    @click.group()
    def cli():
        pass

    @cli.command()
    @click.argument("name")
    @click.option("--output")
    @click.option("--pair", nargs=2)
    @click.option("--force", is_flag=True)
    def run(name, output, pair, force):
        raise AssertionError("The guard must not invoke a callback.")

    roots = {"tool": cli}
    assert command_reference_problems(["tool", "run", "case", "--pair", "x", "y", "--force"], roots) == []
    for argv in [
        ["tool", "missing"],
        ["tool", "run", "case", "--missing"],
        ["tool", "run", "case", "--pair", "x"],
        ["tool", "run", "--output", "--force", "case"],
        ["tool", "run", "case", "--force=yes"],
        ["tool", "run"],
        ["tool", "run", "case", "extra"],
    ]:
        assert command_reference_problems(argv, roots), argv
    good = {"questions": [{"answer": {"form": "supply", "argv": ["tool", "run", "case"], "option": "--output"}}]}
    assert not fix_reference_problems(good, roots)
    bad = {
        "questions": [
            {"answer": {"form": "choose", "argv": ["tool", "run", "case"]}, "choices": [{"args": ["--pair", "x"]}]}
        ]
    }
    assert fix_reference_problems(bad, roots)
