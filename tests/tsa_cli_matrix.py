"""Bind the reviewed payload matrix to individual CLI launches, never to response counts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import os
from contextlib import contextmanager
from pathlib import Path

ROUTES = {"in-process": ("process", 8192), "subprocess": ("child", 8192), "compact": ("process", 128)}
HERE = Path(__file__).resolve().parent
_ACTIVE = None


def observed(identity):
    """The hook supplies a child registration id or the final runner (pid, render) pair."""
    if _ACTIVE is not None:
        _ACTIVE.append(identity)


@contextmanager
def witness(case, slot):
    """Tag exactly one fixture invocation. Inner children cannot witness an outer in-process call."""
    global _ACTIVE
    if _ACTIVE is not None or os.environ.get("TSA_MATRIX_CASE"):
        raise ValueError("nested coverage witness")
    os.environ["TSA_MATRIX_CASE"] = case
    _ACTIVE = []
    try:
        yield
        [identity] = [key for key in _ACTIVE if isinstance(key, str) == (slot == "subprocess")]
        test = os.environ["PYTEST_CURRENT_TEST"].rsplit(" ", 1)[0]
        claim = {"test": test, "case": case, "slot": slot, "identity": identity}
        path = Path(os.environ["TSA_CONFORMANCE_DIR"]) / f"{os.getpid()}.witness"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(claim) + "\n")
    finally:
        _ACTIVE = None
        del os.environ["TSA_MATRIX_CASE"]


def inventory():
    folder = HERE / "cli" if (HERE / "cli/payload_coverage.json").exists() else HERE
    registry = next(
        p
        for pattern in ("*/payloads.json", "*/utils/payloads.json", "src/*/core/payloads.json")
        for p in HERE.parent.glob(pattern)
        if p.parent.joinpath("tsa_cli_core.py").is_file()
    )

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    matrix = read(folder / "payload_coverage.json")
    if matrix["format"] != 1 or set(matrix["transports"]) != ROUTES.keys():
        raise ValueError("unexpected matrix format or transports")
    return read(registry), matrix["cells"], read(folder / "payload_variants.json")


def obligations(registry, rows, review):
    """The registry controls outcomes; the independent review list controls variants and exclusions.

    The companion registry test separately checks both directions against Click, including aliases.
    """
    commands = registry["commands"]
    expected, variants, represented = {}, {"witnessed": [], "excluded": []}, set()
    for row in rows:
        if set(row) != {"command", "variant", "outcome", *ROUTES}:
            raise ValueError(f"wrong transport slots: {row}")
        command, variant, status = row["command"], row["variant"], row["outcome"]
        if (command, variant, status, "compact") in expected:
            raise ValueError(f"duplicate case: {row}")
        if command not in commands or not isinstance(variant, str) or not variant.strip():
            raise ValueError(f"unknown command or empty variant: {row}")
        declaration = commands[commands[command].get("alias_of", command)]
        declared = status in declaration["outcomes"]
        pair = command, status
        if not declared and (status != "needs_input" or pair in represented):
            raise ValueError(f"unexpected outcome: {row}")
        represented.add(pair)
        excluded = isinstance(row["compact"], dict)
        if status == "needs_input" and declared and excluded:
            raise ValueError(f"an asking command requires a question witness: {row}")
        if not declared and not excluded:
            raise ValueError(f"undeclared outcome given a witness: {row}")
        variants["excluded" if excluded else "witnessed"].append(f"{command} | {variant} | {status}")
        for slot in ROUTES:
            node = row[slot]
            if excluded:
                if (
                    not isinstance(node, dict)
                    or set(node) != {"unreachable"}
                    or not isinstance(node["unreachable"], str)
                    or not node["unreachable"].strip()
                ):
                    raise ValueError(f"empty exclusion or inconsistent routes: {row}")
                node = None
            elif not isinstance(node, str) or not node.strip():
                raise ValueError(f"missing test or inconsistent routes: {row}")
            expected[command, variant, status, slot] = node
    for kind, entries in variants.items():
        if sorted(entries) != sorted(review[kind]):
            raise ValueError(f"table disagrees with reviewed variants ({kind}): {set(entries) ^ set(review[kind])}")
    if represented != {(c, s) for c in commands for s in ("ok", "error", "needs_input")}:
        raise ValueError("every leaf requires all outcomes, including non-asking paths")
    return expected


def _replaced_callback(record):
    """No wildcard exemption: only the tests that replace a leaf with a raising stub."""
    if record.get("case") != "!callback-replaced":
        return False
    folder = "tests/cli" if record["tool"] == "pypots-cli" else "tests"
    nodes = {f"{folder}/test_agent_contract.py::test_input_error[{record['command']}]"}
    if record["tool"] == "agentictsa" and record["command"] == "agents":
        nodes.update(
            f"tests/test_telemetry.py::test_only_generic_classes_reach_telemetry[{args}]"
            for args in ("ValueError-input", "RuntimeError-internal")
        )
    if record["test"] not in nodes or record["where"] != "process" or record["status"] != "error":
        raise ValueError(f"unexpected mock marker: {record['test']}")
    return True


def match(tool, expected, claims, producers, passed):
    """Join independent invocation receipts to the conformance controller's eligible records."""
    pairs = {(c, s) for c, _, s, _ in expected}
    reachable = {(c, s) for (c, _, s, _), test in expected.items() if test}
    by_id, used, results = {}, set(), {}
    for record in producers:
        identity = record["id"] or (record["pid"], record["render"])
        if identity in by_id:
            raise ValueError(f"duplicate render: {identity}")
        by_id[identity] = record
    automatic = 0
    for claim in claims:
        case, slot, test = claim["case"], claim["slot"], claim["test"]
        identity = claim["identity"]
        if isinstance(identity, list) and len(identity) == 2 and all(type(x) is int for x in identity):
            identity = tuple(identity)
        elif not isinstance(identity, str) or not identity:
            raise ValueError(f"malformed render identity: {claim}")
        if identity in used:
            raise ValueError(f"duplicate render claim: {identity}")
        used.add(identity)
        r = by_id.get(identity)
        if r is None:
            raise ValueError(f"missing clean producer: {claim}")
        if r["tool"] != tool or r["disposition"] != "producer" or r["problems"] or r["exempt"]:
            raise ValueError(f"not eligible: {claim}")
        if r["test"] != test or r["case"] != case:
            raise ValueError(f"swapped witness: {claim}")
        key = r["command"], case, r["status"], slot
        if expected.get(key) != test:
            raise ValueError(f"unexpected cell or stale node: {key}, {test}")
        if test not in passed:
            raise ValueError(f"node not passed: {test}")
        if key in results:
            raise ValueError(f"duplicate cell: {key}")
        route, bound = ROUTES[slot]
        if r["where"] != route or isinstance(identity, str) != (route == "child"):
            raise ValueError(f"wrong route: {claim}")
        if type(r["bound"]) is not int or r["bound"] != bound:
            raise ValueError(f"wrong bound: {claim}")
        shape = r["transport"]
        if shape not in ("full", "compact") or (slot == "compact" and shape != "compact"):
            raise ValueError(f"wrong representation: {claim}")
        if shape == "compact" and r["detail"] is not True:
            raise ValueError(f"unverified detail: {claim}")
        automatic += int(slot != "compact" and shape == "compact")
        results[key] = dict(
            **claim, command=r["command"], status=r["status"], where=route, bound=bound, representation=shape
        )
    # The contract-adapter and telemetry tests replace the callback itself with a deliberate raise.
    # Their renders remain strictly checked; they neither witness nor disprove real producer branches.
    unreachable = pairs - reachable
    for r in producers:
        if r["tool"] != tool or _replaced_callback(r):
            continue
        pair = r["command"], r["status"]
        # The only partial exclusions are task status variants: no task can persist a tested stage.
        tested = (r["command"], "tested", r["status"], "in-process")
        if pair in unreachable or (r.get("stage") == "tested" and tested in expected and expected[tested] is None):
            raise ValueError(f"production response contradicts exclusion: {pair} in {r['test']}")
    required = {key for key, node in expected.items() if node}
    if required - results.keys():
        raise ValueError(f"missing witnesses: {sorted(required - results.keys())[:10]}")
    return {
        "expected": len(required),
        "matched": len(results),
        "excluded": len(expected) - len(required),
        "automatic_compact": automatic,
        "witnesses": [results[k] for k in sorted(results)],
    }


def verify(session, producers, problems):
    """Release runs only: aggregate after xdist has reported each call back to the controller."""
    try:
        registry, rows, review = inventory()
        expected = obligations(registry, rows, review)
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        passed = {item.nodeid for item in reporter.stats.get("passed", ()) if item.when == "call"}
        passed -= {
            item.nodeid
            for kind in ("error", "failed", "skipped", "xfailed", "xpassed")
            for item in reporter.stats.get(kind, ())
        }
        claims = [
            json.loads(line)
            for path in sorted(Path(os.environ["TSA_CONFORMANCE_DIR"]).glob("*.witness"))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        return match(registry["origin"], expected, claims, producers, passed)
    except (OSError, KeyError, AttributeError, ValueError, TypeError) as error:
        problems.append({"test": "payload matrix", "command": None, "problem": f"matrix: {error}"})
        return {"error": str(error)}
