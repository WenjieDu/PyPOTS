"""Generate source-bound schema-v1 model profiles without importing model implementations."""

import argparse
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

from . import _LEVELS, _STATES, _TASKS, _record
from .templates import COMMON, TASKS

ROOT = Path(__file__).resolve().parents[1]
HEADER = re.compile(r"^([A-Za-z_][A-Za-z_0-9]*)\s*:\s*([a-z_]+),\s*([a-z_]+)$")
REFERENCE = re.compile(r"``([A-Za-z_][A-Za-z_0-9]*)=([^=`]+)::([^`]+)``")


def sections(doc):
    """Extract top-level NumPy-style sections from an AST-cleaned docstring."""
    lines = doc.splitlines()
    starts = [
        i
        for i in range(len(lines) - 1)
        if lines[i] and not lines[i][0].isspace() and re.fullmatch(r"-{3,}", lines[i + 1])
    ]
    result = {}
    for i, start in enumerate(starts):
        name = lines[start]
        if name in result:
            raise ValueError(f"Duplicate docstring section: {name}")
        result[name] = lines[start + 2 : starts[i + 1] if i + 1 < len(starts) else len(lines)]
    return result


def entries(lines):
    """Yield top-level field headings and their folded indented descriptions."""
    heading = None
    body = []
    for line in lines:
        if not line.strip():
            continue
        if not line[0].isspace():
            if heading is not None:
                yield heading, " ".join(body)
            heading, body = line.strip(), []
        elif heading is None:
            raise ValueError("Description without heading")
        else:
            body.append(line.strip())
    if heading is not None:
        yield heading, " ".join(body)


def source_record(root, path, symbol):
    """Resolve package-relative source and verify the declared top-level symbol."""
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".py":
        raise ValueError(f"Invalid evidence path: {path}")
    file = root / relative
    if not file.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Evidence outside package: {path}")
    raw = file.read_bytes()
    tree = ast.parse(raw, filename=path)
    if not any(
        isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == symbol for n in tree.body
    ):
        raise ValueError(f"Missing evidence symbol: {path}::{symbol}")
    return {"kind": "source", "path": path, "symbol": symbol, "sha256": hashlib.sha256(raw).hexdigest()}


def build_profile(root, path, node, doc, parsed):
    task, module, _ = path.relative_to(root).parts
    profile = copy.deepcopy(COMMON)
    for group, fields in TASKS[task].items():
        profile.setdefault(group, {}).update(copy.deepcopy(fields))
    claims, evidence = {}, {}
    for heading, body in entries(parsed["Capabilities"]):
        match = HEADER.fullmatch(heading)
        if not match:
            raise ValueError(f"Invalid capability heading: {heading}")
        key, status, level = match.groups()
        if key in claims or status not in _STATES or level not in _LEVELS:
            raise ValueError(f"Invalid or duplicate capability: {heading}")
        note, sep, refs = body.partition(" Evidence: ")
        if not sep or not note or level == "locally_verified":
            raise ValueError(f"Missing declaration or unmeasured evidence level: {heading}")
        aliases = []
        if refs != "none":
            for ref in refs.split(", "):
                found = REFERENCE.fullmatch(ref)
                if not found:
                    raise ValueError(f"Invalid evidence reference: {ref}")
                alias, source, symbol = found.groups()
                value = source_record(root, source, symbol)
                if alias in evidence and evidence[alias] != value:
                    raise ValueError(f"Conflicting evidence alias: {alias}")
                if alias in aliases:
                    raise ValueError(f"Duplicate evidence alias: {alias}")
                evidence[alias] = value
                aliases.append(alias)
        claims[key] = {"status": status, "evidence_level": level, "note": note, "evidence": aliases}
    profile["missingness"]["processing"] = claims["nan_input"]["note"]
    profile["missingness"]["nan_input"] = claims["nan_input"]["status"]
    profile["missingness"]["all_empty_window"] = claims["all_empty_window"]["status"]
    profile["missingness"]["padding"] = claims["variable_length_padding"]["status"]
    profile["time"]["position_source"] = claims["physical_time_input"]["note"]
    profile["time"]["physical_time_input"] = claims["physical_time_input"]["status"]
    profile["preprocessing"].insert(1, claims["nan_input"]["note"])
    overrides = {}
    for key, value in entries(parsed.get("Profile details", [])):
        if key in overrides:
            raise ValueError(f"Duplicate profile detail: {key}")
        overrides[key] = json.loads(value)
    omit = overrides.pop("limitations.omit", [])
    add = overrides.pop("limitations.add", [])
    profile["limitations"] = [value for i, value in enumerate(profile["limitations"]) if i not in omit] + add
    if "io" in overrides:
        profile["io"] = overrides.pop("io")
    for key, value in overrides.items():
        group, field = key.split(".", 1)
        if group not in ("inputs", "time", "missingness", "outputs") or field not in profile[group]:
            raise ValueError(f"Unknown profile detail: {key}")
        profile[group][field] = value
    first = " ".join(doc.split("\n\n", 1)[0].split())
    summary = re.split(r"(?<=\.)\s+", first, maxsplit=1)[0]
    profile.update(
        schema_version=1,
        task=task,
        model=node.name,
        implementation=f"pypots.{task}.{module}.{node.name}",
        summary=summary,
        claims=claims,
        evidence=evidence,
        sources=[f"Package source {v['path']}::{v['symbol']}" for v in evidence.values()],
    )
    raw = json.dumps(profile, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    _record(raw, task, node.name)
    return raw


def generate(root=ROOT, *, check=False):
    """Generate profiles or return paths whose generated bytes differ (no writes in check mode)."""
    root = Path(root)
    outputs = {}
    for task in sorted(_TASKS):
        for path in sorted((root / task).glob("*/model.py")):
            for node in ast.parse(path.read_bytes(), filename=str(path)).body:
                if not isinstance(node, ast.ClassDef):
                    continue
                doc = ast.get_docstring(node) or ""
                parsed = sections(doc)
                if "Capabilities" not in parsed:
                    continue
                output = root / "model_profiles" / task / f"{node.name}.json"
                if output in outputs:
                    raise ValueError(f"Duplicate model: {output}")
                outputs[output] = build_profile(root, path, node, doc, parsed)
    existing = set((root / "model_profiles").glob("*/*.json"))
    obsolete = sorted(existing - outputs.keys())
    changed = list(obsolete)
    for path, raw in outputs.items():
        if not path.exists() or path.read_bytes() != raw.encode("utf-8"):
            changed.append(path)
    if not check:
        for path in obsolete:
            path.unlink()
        for path in changed:
            if path in outputs:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(outputs[path].encode("utf-8"))
    return sorted(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    changed = generate(check=args.check)
    for path in changed:
        print(path.relative_to(ROOT))
    return int(args.check and bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
