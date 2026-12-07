"""Reviewable AST fingerprint of the migrated artifact check producers."""

import argparse
import ast
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path


def sites(source, reasons):
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    rows, raises = Counter(), set()
    for call in ast.walk(tree):
        if isinstance(call, ast.Return) and isinstance(call.value, ast.Constant) and call.value.value in reasons:
            kind, names = "format_return", [call.value.value]
        elif (
            isinstance(call, ast.Tuple)
            and call.elts
            and isinstance(call.elts[0], ast.Constant)
            and call.elts[0].value in reasons
        ):
            kind, names = "constructor_issue", [call.elts[0].value]
        elif not isinstance(call, ast.Call):
            continue
        else:
            kind = getattr(call.func, "id", getattr(call.func, "attr", None))
            if kind in ("refusal", "_refusal", "_diagnostic") and len(call.args) > 1:
                value = call.args[0 if kind == "_diagnostic" else 1]
                branches = [value.body, value.orelse] if isinstance(value, ast.IfExp) else [value]
                names = sorted(
                    {
                        branch.value
                        for branch in branches
                        if isinstance(branch, ast.Constant) and branch.value in reasons
                    }
                )
            else:
                continue
        if not names:
            continue
        conditions = []
        node = call
        function = "<module>"
        while node in parents:
            child, node = node, parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = node.name
                break
            if isinstance(node, ast.Raise) and node.exc is call and kind == "refusal":
                raises.add(node.lineno)
            if isinstance(node, (ast.If, ast.While)):
                conditions.append(
                    ("else" if child in node.orelse else "body", ast.dump(node.test, include_attributes=False))
                )
            elif isinstance(node, ast.ExceptHandler):
                conditions.append(("except", ast.dump(node.type, include_attributes=False) if node.type else "*"))
        digest = sha256(repr(conditions).encode()).hexdigest()[:20]
        for name in names:
            rows[(function, kind, name, digest)] += 1
    return rows, raises


def snapshot(package, registry):
    names = {name for name, entry in registry["reasons"].items() if "artifact_checks" in entry["groups"]}
    current, required = {}, {}
    for file in sorted(package.rglob("*.py")):
        rows, raises = sites(file.read_text(encoding="utf-8"), names)
        if rows:
            rel = file.relative_to(package).as_posix()
            current[rel] = [[*key, count] for key, count in sorted(rows.items())]
            required[rel] = raises
    return current, required


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update the snapshot only after reviewing the producer changes."
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    package = here.parents[1] / "pypots"
    registry = json.loads((package / "utils/reasons.json").read_text(encoding="utf-8"))
    result, _ = snapshot(package, registry)
    text = json.dumps(result, indent=2) + "\n"
    if args.write:
        (here / "round7b_artifacts_sites.json").write_text(text, encoding="utf-8")
    else:
        print(text, end="")
