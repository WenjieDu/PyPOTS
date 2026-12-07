"""Review all raises in registered-producer modules, including untyped and dynamic ones."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

# Positional reason arguments in the producer helpers. The keyword form is
# handled separately. Scope also includes the owning modules and reviewed gates.
REASON_ARGS = {
    "refusal": 1,
    "_refusal": 1,
    "registered_error": 2,
    "reason_fields": 1,
    "question": 1,
    "ask": 0,
    "require": 1,
    "finding": 1,
    "find": 2,
    "_diagnostic": 0,
}
PRODUCER_HELPERS = {
    "refusal",
    "_refusal",
    "registered_error",
    "reason_fields",
    "composition_problem",
    "composition_refusal",
    "enforce_limit",
    "_resource_bound",
    "require_binding",
    "finding",
    "_diagnostic",
    "question",
    "ask",
    "require",
}
ERROR_WRAPPERS = {"refusal", "_refusal", "registered_error", "classified", "stated", "composition_problem"}
DYNAMIC_WRAPPERS = {"composition_refusal", "forward_failure"}


def name(node):
    return getattr(node, "id", getattr(node, "attr", None))


def reason_expression(call):
    for item in call.keywords:
        if item.arg == "reason":
            return item.value
    index = REASON_ARGS.get(name(call.func))
    return call.args[index] if index is not None and len(call.args) > index else None


def registered_literal(value, reasons):
    if isinstance(value, ast.Constant):
        return isinstance(value.value, str) and value.value in reasons
    if isinstance(value, ast.IfExp):
        return registered_literal(value.body, reasons) or registered_literal(value.orelse, reasons)
    return False


def has_producer(tree, reasons):
    """Find literal and dynamic producer shapes, not only recognized typed raises."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if name(node.func) in PRODUCER_HELPERS or registered_literal(reason_expression(node), reasons):
                return True
        elif isinstance(node, ast.Dict):
            if any(
                isinstance(key, ast.Constant) and key.value == "reason" and registered_literal(value, reasons)
                for key, value in zip(node.keys, node.values)
            ):
                return True
        elif (
            isinstance(node, ast.Return)
            and registered_literal(node.value, reasons)
            or isinstance(node, ast.Tuple)
            and node.elts
            and registered_literal(node.elts[0], reasons)
        ):
            return True
    return False


def raised(exc):
    """The constructor (or raised value) and the reason visible in the raise expression."""
    if exc is None:
        return "<bare>", "none"
    reason = "none"
    if isinstance(exc, ast.Call):
        value = reason_expression(exc)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            reason = value.value
        elif value is not None or name(exc.func) in DYNAMIC_WRAPPERS:
            reason = "<dynamic>"
        if name(exc.func) in ERROR_WRAPPERS | DYNAMIC_WRAPPERS and exc.args:
            exc = exc.args[0]
    if isinstance(exc, ast.Call):
        constructor = ast.unparse(exc.func)
    elif isinstance(exc, (ast.Name, ast.Attribute)) and name(exc)[:1].isupper():
        constructor = ast.unparse(exc)
    else:
        constructor = f"<value {ast.unparse(exc)}>"
        if reason == "none":
            reason = "<dynamic>"

    return constructor, reason


def raises(tree):
    """Aggregate every raise, independently of whether its expression is reason-bearing."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    rows = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise):
            continue
        constructor, reason = raised(node.exc)
        parts = []
        current = node
        while current in parents:
            current = parents[current]
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                parts.append(current.name)
        function = ".".join(reversed(parts)) or "<module>"
        rows[function, constructor, reason] += 1
    return [[*key, count] for key, count in sorted(rows.items())]


def paths():
    here = Path(__file__).resolve().parent
    root = next(path for path in here.parents if (path / "pyproject.toml").is_file())
    package = next(path for path in (root / "ai4ts", root / "pypots", root / "src/agentictsa") if path.is_dir())
    registry_path = next(package.rglob("reasons.json"))
    return here, package, json.loads(registry_path.read_text(encoding="utf-8"))


def owner_modules(package, registry):
    """Resolve each registry owner in the package, including a declared module family."""
    result = set()
    for entry in registry["reasons"].values():
        owner = Path(entry["module"])
        parts = owner.parts
        if package.name in parts:
            owner = Path(*parts[parts.index(package.name) + 1 :])
        path = package / owner
        if path.is_file():
            result.add(path.relative_to(package).as_posix())
    result.update(p.relative_to(package).as_posix() for p in package.rglob("tsa_cli_core.py"))
    return result


def snapshot(package, registry, *, source_overrides=None):
    """Inventory production sources; overrides are for in-memory regression mutations only."""
    source_overrides = source_overrides or {}
    names = set(registry["reasons"])
    owners = owner_modules(package, registry)
    result = {}
    for file in sorted(package.rglob("*.py")):
        rel = file.relative_to(package).as_posix()
        source = source_overrides.get(rel)
        if source is None:
            source = file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        if rel in owners or has_producer(tree, names):
            result[rel] = raises(tree)
    return result


def render(result):
    """One row per function/constructor/reason, so changes remain human-reviewable."""
    groups = []
    for file, rows in result.items():
        key = json.dumps(file)
        if not rows:
            groups.append(f"  {key}: []")
        else:
            body = ",\n".join("    " + json.dumps(row, ensure_ascii=False) for row in rows)
            groups.append(f"  {key}: [\n{body}\n  ]")
    return "{\n" + ",\n".join(groups) + "\n}\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rewrite only after reviewing every changed raise row.")
    args = parser.parse_args()
    here, package, registry = paths()
    current = render(snapshot(package, registry))
    if args.write:
        (here / "round7b_raise_inventory.json").write_text(current, encoding="utf-8")
    else:
        print(current, end="")
