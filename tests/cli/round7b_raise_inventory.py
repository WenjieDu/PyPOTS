"""Review every package module, including untyped and dynamic raises."""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

# Positional reason arguments in the producer helpers. The keyword form is
# handled separately. Scope is every Python module, without exclusions.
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
ERROR_WRAPPERS = {"refusal", "_refusal", "registered_error", "classified", "stated", "composition_problem"}
DYNAMIC_WRAPPERS = {"composition_refusal", "forward_failure"}


def structure(node):
    """The node as `ast.dump` writes it since Python 3.13. Older versions also write the empty fields."""
    text = re.sub(r"(, )?\b\w+=\[\]", "", ast.dump(node, include_attributes=False))
    return text.replace("(, ", "(")


def name(node):
    return getattr(node, "id", getattr(node, "attr", None))


def reason_expression(call):
    for item in call.keywords:
        if item.arg == "reason":
            return item.value
    index = REASON_ARGS.get(name(call.func))
    return call.args[index] if index is not None and len(call.args) > index else None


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


def snapshot(package, registry, *, source_overrides=None):
    """Inventory all package modules, including those with no registered producer."""
    source_overrides = source_overrides or {}
    result = {}
    for file in sorted(package.rglob("*.py")):
        rel = file.relative_to(package).as_posix()
        source = source_overrides.get(rel)
        if source is None:
            source = file.read_text(encoding="utf-8")
        result[rel] = raises(ast.parse(source, filename=rel))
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
