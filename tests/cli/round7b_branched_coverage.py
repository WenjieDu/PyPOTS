"""Reviewed branches of the shared contract and tool-owned child conditions."""

import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path

from tests.cli.round7b_raise_inventory import structure


def snapshot(package):
    targets = {
        "tsa_cli_core.py": {"detail_path_problem", "render", "wrap"},
        "agent_contract.py": {"invoke"},
        "common.py": {"unsupported_child"},
        "backtest.py": {"_child_failure"},
    }
    result = {}
    for path in sorted(package.rglob("*.py")):
        names = targets.get(path.name, set())
        if not names:
            continue
        rows = []
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef) or node.name not in names:
                continue
            body = structure(node)
            if node.name == "invoke" and "detail_path_problem" not in body:
                continue
            rows.append([node.name, sha256(body.encode()).hexdigest()])
        if rows:
            result[path.relative_to(package).as_posix()] = rows
    return result


def package_path():
    here = Path(__file__).resolve().parent
    root = next(path for path in here.parents if (path / "pyproject.toml").is_file())
    return next(path for path in (root / "ai4ts", root / "pypots", root / "src/agentictsa") if path.is_dir())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = json.dumps(snapshot(package_path()), indent=2) + "\n"
    if args.write:
        Path(__file__).with_name("round7b_branched_sites.json").write_text(result)
    else:
        print(result, end="")
