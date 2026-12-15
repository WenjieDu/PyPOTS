"""Check every tsa-cli/1 response a test run renders against its tool's payload registry (round 8 §11).

This file and tsa_cli_child/site/sitecustomize.py are identical in AI4TS, PyPOTS and AgenticTSA. A conftest.py imports
the hooks below. Each response, in the test process or in a CLI child it starts, is recorded and checked:
- the document against the envelope contract, and its stdout against the full response;
- the data of a declared command against its outcome, for a reader and, strictly, for its producer.

Records go to TSA_CONFORMANCE_DIR, shared by xdist workers and children; the controller aggregates them at the end.
Problems are reported; with TSA_CONFORMANCE_STRICT=1 they fail the run (from round 8b on). A test that renders an
invalid response on purpose, or kills a CLI child before it responds, is marked `tsa_cli_nonconforming`.
"""

import importlib.abc
import itertools
import json
import os
import shlex
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

CORES = {"ai4ts.tsa_cli_core", "pypots.utils.tsa_cli_core", "agentictsa.core.tsa_cli_core"}
# A CLI child is named by its console script or by the module that holds its entry point.
CLI_MARKERS = ("ai4ts-cli", "ai4ts.cli", "pypots-cli", "pypots.cli", "agentictsa")
CHILD = Path(__file__).resolve().parent / "tsa_cli_child" / "site"
EXEMPT = "TSA_CONFORMANCE_EXEMPT"
_serial = itertools.count()


def _out():
    return Path(os.environ["TSA_CONFORMANCE_DIR"])


def _write(record):
    with (_out() / f"{os.getpid()}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def examine(core, document, text, where):
    """Problems of one rendered response: its envelope, its stdout and its declared payload."""
    problems = [f"envelope: {item}" for item in core.check(document)]
    try:
        shown = json.loads(text)
        fallback = any(item.get("reason") == "DETAIL_WRITE_FAILED" for item in shown.get("diagnostics", ()))
        if shown.get("complete") is False:
            core.load_child(text, shown["detail"]["path"])
        elif not fallback and {key: value for key, value in shown.items() if key != "detail"} != json.loads(
            core.encode(document)
        ):
            problems.append("stdout: a complete response differs from the document")
    except (ValueError, KeyError, TypeError) as error:
        problems.append(f"stdout: {error}")
    registry_path = Path(core.__file__).with_name("payloads.json")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("origin") == document.get("tool") and "payloads" in document:
        entry = core._entry(registry, document["command"])
        schema = (entry or {}).get("outcomes", {}).get(document["status"])
        if schema is None:
            problems.append(f"payload: {document['command']} declares no {document['status']} outcome")
        elif document["data"]:
            for strict in (False, True):
                problems += [
                    f"payload ({'producer' if strict else 'reader'}): {item}"
                    for item in core.payload_value_problems(
                        schema, document["data"], strict=strict, review_keys=registry.get("review_keys")
                    )
                ]
    return {
        "where": where,
        "tool": document.get("tool"),
        "command": document.get("command"),
        "status": document.get("status"),
        "payloads": document.get("payloads"),
        "compact": '"complete":false' in text,
        "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0],
        "correlation": os.environ.get("TSA_CONFORMANCE_ID"),
        "exempt": os.environ.get(EXEMPT) == "1",
        "problems": problems,
    }


def wrap(core, where):
    original = core.render

    def render(document, *args, **kwargs):
        text, code = original(document, *args, **kwargs)
        try:
            record = examine(core, document, text, where)
        except Exception as error:  # noqa: BLE001 - an instrumentation failure is itself a finding
            record = {"where": where, "problems": [f"instrumentation: {type(error).__name__}: {error}"]}
        _write(record)
        return text, code

    core.render = render


class _Hook(importlib.abc.MetaPathFinder):
    """Wrap each shared core when it is first imported, without importing anything early."""

    def find_spec(self, name, path, target=None):
        if name not in CORES:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            if (spec := finder.find_spec(name, path, target)) is not None:
                break
        else:
            return None
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            wrap(module, "child" if os.environ.get("TSA_CONFORMANCE_ID") else "process")

        spec.loader.exec_module = exec_module
        return spec


def install():
    """Wrap the cores of this process; already-imported cores are wrapped in place."""
    for name in CORES & set(sys.modules):
        wrap(sys.modules[name], "process")
    sys.meta_path.insert(0, _Hook())


def _expected_child(argv):
    """Whether ARGV starts one of the three CLIs in machine mode."""
    words = [str(part) for part in argv] if isinstance(argv, (list, tuple)) else shlex.split(str(argv))
    text = " ".join(words)
    return "--json" in words and any(marker in text for marker in CLI_MARKERS)


def _register_children():
    original = subprocess.Popen.__init__

    def __init__(self, args, *rest, **kwargs):
        if _expected_child(args):
            correlation = uuid.uuid4().hex
            env = dict(kwargs.get("env") or os.environ)
            env["TSA_CONFORMANCE_ID"] = correlation
            env["TSA_CONFORMANCE_DIR"] = os.environ["TSA_CONFORMANCE_DIR"]
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(CHILD), env.get("PYTHONPATH", "")]))
            kwargs["env"] = env
            _write({"expected": correlation, "exempt": os.environ.get(EXEMPT) == "1", "argv": [str(part) for part in (args if isinstance(args, (list, tuple)) else [args])],
                    "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0]})  # fmt: skip
        original(self, args, *rest, **kwargs)

    subprocess.Popen.__init__ = __init__


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "tsa_cli_nonconforming: the test renders an invalid response or kills a CLI child on purpose"
    )
    if not os.environ.get("TSA_CONFORMANCE_DIR"):
        os.environ["TSA_CONFORMANCE_DIR"] = tempfile.mkdtemp(prefix="tsa-conformance-")
    install()
    _register_children()


def pytest_runtest_setup(item):
    if item.get_closest_marker("tsa_cli_nonconforming"):
        os.environ[EXEMPT] = "1"
    else:
        os.environ.pop(EXEMPT, None)


def aggregate(directory):
    """Responses, problems and expected children without a record, from every process of the run."""
    responses, expected, seen = [], {}, set()
    for path in Path(directory).glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "expected" in record:
                expected[record["expected"]] = record
            elif "started" not in record:
                seen.add(record.get("correlation"))
                responses.append(record)
    missing = [record for correlation, record in expected.items() if correlation not in seen and not record["exempt"]]
    return responses, missing


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput"):
        return
    responses, missing = aggregate(os.environ["TSA_CONFORMANCE_DIR"])
    problems = [
        (record, problem) for record in responses if not record.get("exempt") for problem in record.get("problems", ())
    ]
    cells = {}
    for record in responses:
        transport = "compact" if record.get("compact") else record.get("where", "process")
        cell = cells.setdefault(f"{record.get('tool')} {record.get('command')}", {}).setdefault(
            record.get("status"), {}
        )
        tests = cell.setdefault(transport, [])
        if len(tests) < 3 and record.get("test") not in tests:
            tests.append(record.get("test"))
    summary = {
        "responses": len(responses),
        "children_expected_without_record": [record["argv"] for record in missing],
        "problems": [
            {"command": f"{r.get('tool')} {r.get('command')}", "problem": p, "test": r.get("test")} for r, p in problems
        ],
        "cells": dict(sorted(cells.items())),
    }
    Path(os.environ["TSA_CONFORMANCE_DIR"], "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"tsa-cli conformance: {summary['responses']} responses, {len(problems)} problems, "
            f"{len(missing)} expected children without a record ({os.environ['TSA_CONFORMANCE_DIR']})"
        )
        for record, problem in problems[:20]:
            reporter.write_line(f"  {record.get('tool')} {record.get('command')}: {problem} [{record.get('test')}]")
    if os.environ.get("TSA_CONFORMANCE_STRICT") == "1" and (problems or missing):
        session.exitstatus = 1
