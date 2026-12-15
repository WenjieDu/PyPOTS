"""Check every tsa-cli/1 response a test run renders, and the stdout that carries it (round 8 §11).

This file and tsa_cli_child/site/sitecustomize.py are identical in AI4TS, PyPOTS and AgenticTSA. A conftest.py imports
the pytest hooks below.

- **Payload.** `core.finish` is wrapped: a producer's response of an active command is checked against the registry
  that finished it, as a reader and strictly, with its marker; a control or fallback response must carry no marker.
- **Transport.** `core.render` is wrapped: the rendered text must be one valid document whose full response (from its
  detail file when there is one) equals the finished document. In process, the stdout of each `CliRunner.invoke` must
  be exactly the last document it rendered; a mocked child renders before the command it serves. For a CLI child, the parent registers the invocation before launch; the child
  writes a start record and its response; the parent records the stdout and exit code it received.
- **Aggregation.** At session end the controller matches every registration with one start, one response and one
  transport record, and reports unmatched, duplicated and disagreeing records.

Records go to TSA_CONFORMANCE_DIR, shared by xdist workers and children. Problems are reported; with
TSA_CONFORMANCE_STRICT=1 they fail the run (round 8b on). A test that renders an invalid response, or stops a CLI
child, on purpose is marked `tsa_cli_nonconforming("<command>", ...)`: only those commands' problems are excused,
excused responses never count as coverage, and a marker that excuses nothing is itself a problem.

Supported children: `subprocess.Popen` (and so `run`, `check_output`) with argv as a list or a shell string, whose
first word is a console script (`ai4ts-cli`, `pypots-cli`, `agentictsa`) or a Python interpreter running `-c` code
that imports a CLI module or `-m` one of the three packages, in machine mode (`--json`, `--detail-output` or
`--record-output` before any `--`). An environment passed positionally to Popen is not supported.
"""

import hashlib
import importlib.abc
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

CORES = {"ai4ts.tsa_cli_core", "pypots.utils.tsa_cli_core", "agentictsa.core.tsa_cli_core"}
CONSOLE_SCRIPTS = {"ai4ts-cli", "pypots-cli", "agentictsa"}
PACKAGES = {"ai4ts", "pypots", "agentictsa"}
CLI_CODE = re.compile(r"\b(?:ai4ts\.cli|pypots\.cli|agentictsa\.cli|from agentictsa import)\b")
MACHINE_OPTIONS = {"--json", "--detail-output", "--record-output"}
CHILD = Path(__file__).resolve().parent / "tsa_cli_child" / "site"
EXEMPT = "TSA_CONFORMANCE_EXEMPT"
_finished = {}  # id(document) -> (document, disposition, problems), from finish to render
_rendered = []  # stdout texts rendered in this process, for CliRunner.invoke (a mocked child renders earlier)


def _out():
    return Path(os.environ["TSA_CONFORMANCE_DIR"])


def _test():
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0]


def _exempt():
    return json.loads(os.environ.get(EXEMPT) or "[]")


def _write(record):
    with (_out() / f"{os.getpid()}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _fallback(document):
    diagnostics = document.get("diagnostics")
    return isinstance(diagnostics, list) and any(
        isinstance(item, dict) and item.get("reason") == "RESPONSE_CONSTRUCTION_FAILED" for item in diagnostics
    )


def payload_problems(core, registry, document, disposition):
    """Problems of a finished DOCUMENT's marker and data against the REGISTRY that finished it."""
    marked = "payloads" in document
    if disposition != "producer":
        return [f"payload: a {disposition} response carries a marker"] if marked else []
    generation = core.payload_generation(registry, document["command"])
    if generation is None:
        return ["payload: an inactive command's response carries a marker"] if marked else []
    problems = [] if document.get("payloads") == generation else [f"payload: the marker is not generation {generation}"]
    schema = core._entry(registry, document["command"])["outcomes"].get(document["status"])
    if schema is None:
        return [*problems, f"payload: {document['command']} declares no {document['status']} outcome"]
    data = dict(document["data"])
    if "unstable" in data:
        unstable = data.pop("unstable")
        if document["status"] == "error" or not isinstance(unstable, dict) or not unstable:
            problems.append("payload: unstable is a non-empty object, and never in an error")
    for strict in (False, True):
        problems += [
            f"payload ({'producer' if strict else 'reader'}): {item}"
            for item in core.payload_value_problems(
                schema, data, strict=strict, review_keys=registry.get("review_keys")
            )
        ]
    return problems


def transport_problems(core, document, text, code):
    """Problems of the stdout TEXT and exit CODE rendered from a finished DOCUMENT."""
    try:
        shown = json.loads(text)
    except ValueError:
        return ["transport: stdout is not one JSON document"]
    problems = [f"transport: {item}" for item in core.check(shown)]
    if code != core.exit_code(document["diagnostics"]):
        problems.append("transport: the exit code disagrees with the diagnostics")
    try:
        full = core.load_child(text)
    except ValueError as error:
        return [*problems, f"transport: {error}"]
    fallback = any(item.get("reason") == "DETAIL_WRITE_FAILED" for item in shown.get("diagnostics", ()))
    if not fallback and full != json.loads(core.encode(document)):
        problems.append("transport: the full response differs from the finished document")
    if shown.get("complete") is False and "payloads" in shown and set(shown["data"]) - {"stage"}:
        problems.append("transport: an active command's compact data keeps stage only")
    return problems


def _record(core, document, text, code, where):
    entry = _finished.pop(id(document), None)
    disposition, problems = ("helper", []) if entry is None or entry[0] is not document else entry[1:]
    if _fallback(document):
        disposition = "fallback"
    problems = [*problems, *transport_problems(core, document, text, code)]
    _write(
        {
            "kind": "response",
            "where": where,
            "id": os.environ.get("TSA_CONFORMANCE_ID") if where == "child" else None,
            "tool": document.get("tool"),
            "command": document.get("command"),
            "status": document.get("status"),
            "disposition": disposition,
            "transport": "compact" if '"complete":false' in text else "full",
            "stdout_sha256": _sha256((text + "\n").encode("utf-8")),  # click.echo ends the document with a newline
            "code": code,
            "test": _test(),
            "exempt": _exempt(),
            "problems": problems,
        }
    )


def wrap(core, where):
    """Wrap one copy of the shared core: finish checks the payload, render checks and records the transport."""
    finish, render = core.finish, core.render

    def checked_finish(tool, command, registry, **kwargs):
        document = finish(tool, command, registry, **kwargs)
        try:
            disposition = "fallback" if _fallback(document) else "control" if kwargs.get("control") else "producer"
            problems = payload_problems(core, registry, document, disposition)
        except Exception as error:  # noqa: BLE001 - an instrumentation failure is itself a finding
            disposition, problems = "producer", [f"instrumentation: {type(error).__name__}: {error}"]
        _finished[id(document)] = (document, disposition, problems)
        return document

    def checked_render(document, *args, **kwargs):
        text, code = render(document, *args, **kwargs)
        try:
            _record(core, document, text, code, where)
        except Exception as error:  # noqa: BLE001 - an instrumentation failure is itself a finding
            _write({"kind": "response", "where": where, "id": os.environ.get("TSA_CONFORMANCE_ID"),
                    "test": _test(), "exempt": _exempt(),
                    "problems": [f"instrumentation: {type(error).__name__}: {error}"]})  # fmt: skip
        _rendered.append(text)
        return text, code

    core.finish, core.render = checked_finish, checked_render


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


def cli_child(args):
    """Whether ARGS start one of the three CLIs in machine mode (see the module docstring)."""
    words = [os.fsdecode(word) for word in args] if isinstance(args, (list, tuple)) else shlex.split(os.fsdecode(args))
    if not words:
        return False
    name, rest = Path(words[0]).name, words[1:]
    if name not in CONSOLE_SCRIPTS:
        if not (name.startswith("python") or words[0] == sys.executable):
            return False
        while rest and rest[0].startswith("-") and rest[0] not in ("-c", "-m"):
            rest = rest[2:] if rest[0] in ("-W", "-X") else rest[1:]
        if len(rest) < 2 or rest[0] not in ("-c", "-m"):
            return False
        if rest[0] == "-c" and not CLI_CODE.search(rest[1]):
            return False
        if rest[0] == "-m" and rest[1].split(".")[0] not in PACKAGES:
            return False
        rest = rest[2:]
    options = rest[: rest.index("--")] if "--" in rest else rest
    return any(option.split("=", 1)[0] in MACHINE_OPTIONS for option in options)


def _register_children():
    original_init, original_communicate = subprocess.Popen.__init__, subprocess.Popen.communicate

    def __init__(self, args, *rest, **kwargs):
        self._tsa_conformance_id = None
        if cli_child(args):
            correlation = uuid.uuid4().hex
            env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
            env.update(TSA_CONFORMANCE_ID=correlation, TSA_CONFORMANCE_DIR=os.environ["TSA_CONFORMANCE_DIR"])
            env[EXEMPT] = os.environ.get(EXEMPT, "[]")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(CHILD), env.get("PYTHONPATH", "")]))
            kwargs["env"] = env
            self._tsa_conformance_id = correlation
            words = [os.fsdecode(word) for word in args] if isinstance(args, (list, tuple)) else [os.fsdecode(args)]
            _write({"kind": "expected", "id": correlation, "argv": words, "test": _test(), "exempt": _exempt()})
        original_init(self, args, *rest, **kwargs)

    def communicate(self, *args, **kwargs):
        stdout, stderr = original_communicate(self, *args, **kwargs)
        if getattr(self, "_tsa_conformance_id", None) and self.returncode is not None:
            data = stdout.encode("utf-8") if isinstance(stdout, str) else stdout
            _write({"kind": "transport", "id": self._tsa_conformance_id, "captured": data is not None,
                    "stdout_sha256": _sha256(data) if data is not None else None, "code": self.returncode})  # fmt: skip
        return stdout, stderr

    subprocess.Popen.__init__, subprocess.Popen.communicate = __init__, communicate


def _check_runner():
    """The stdout of each in-process CliRunner invocation is exactly the documents it rendered."""
    from click.testing import CliRunner

    original = CliRunner.invoke

    def invoke(self, *args, **kwargs):
        start = len(_rendered)
        result = original(self, *args, **kwargs)
        texts = _rendered[start:]
        if texts and result.stdout_bytes != (texts[-1] + "\n").encode("utf-8"):
            _write({"kind": "response", "where": "process", "id": None, "test": _test(), "exempt": _exempt(),
                    "problems": ["transport: stdout is not exactly the rendered response"]})  # fmt: skip
        return result

    CliRunner.invoke = invoke


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "tsa_cli_nonconforming(*commands): the test renders an invalid response of, or stops a CLI child running, "
        "these commands on purpose",
    )
    if not os.environ.get("TSA_CONFORMANCE_DIR"):
        os.environ["TSA_CONFORMANCE_DIR"] = tempfile.mkdtemp(prefix="tsa-conformance-")
    install()
    _register_children()
    _check_runner()


def pytest_runtest_setup(item):
    marker = item.get_closest_marker("tsa_cli_nonconforming")
    if marker is None:
        os.environ.pop(EXEMPT, None)
        return
    commands = list(marker.args)
    os.environ[EXEMPT] = json.dumps(commands)
    _write({"kind": "exemption", "test": item.nodeid, "commands": commands})


def _excused(record, commands):
    """Whether one of the excused COMMANDS is the record's command, or appears in a child's argv."""
    if record.get("command") in commands:
        return True
    argv = record.get("argv", ())
    return any(
        any(argv[index : index + len(words)] == words for index in range(len(argv)))
        for words in (command.split() for command in commands)
    )


def aggregate(directory):
    """(problems, producers): every problem as {"test", "command", "problem"}, and the producer responses."""
    records = [
        json.loads(line)
        for path in sorted(Path(directory).glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    by_kind = {}
    for record in records:
        by_kind.setdefault(record.get("kind"), []).append(record)
    problems, used = [], set()

    def report(record, problem):
        if _excused(record, record.get("exempt") or ()):
            used.add(record.get("test"))
            return
        problems.append({"test": record.get("test"), "command": record.get("command"), "problem": problem})

    expected = {record["id"]: record for record in by_kind.get("expected", ())}
    started, transports, responses = {}, {}, {}
    for kind, table in (("started", started), ("transport", transports)):
        for record in by_kind.get(kind, ()):
            table.setdefault(record["id"], []).append(record)
    for record in by_kind.get("response", ()):
        for problem in record.get("problems", ()):
            report(record, problem)
        if record.get("id"):
            responses.setdefault(record["id"], []).append(record)
    for correlation, record in expected.items():
        start, result, transport = (table.get(correlation, []) for table in (started, responses, transports))
        for name, found in (("start", start), ("response", result), ("transport", transport)):
            if len(found) != 1:
                report(record, f"child: {len(found)} {name} records for {' '.join(record['argv'][:6])}")
        if len(result) == len(transport) == 1 and transport[0]["captured"]:
            if transport[0]["stdout_sha256"] != result[0]["stdout_sha256"]:
                report(result[0], "child: the stdout received is not the rendered response")
            if transport[0]["code"] != result[0]["code"]:
                report(result[0], "child: the exit code received is not the response's")
    for table, name in ((started, "start"), (responses, "response"), (transports, "transport")):
        for correlation in table.keys() - expected.keys():
            problems.append({"test": table[correlation][0].get("test"), "command": None,
                             "problem": f"child: a {name} record without a registration"})  # fmt: skip
    for record in by_kind.get("exemption", ()):
        if record["test"] not in used:
            problems.append({"test": record["test"], "command": None, "problem": "an exemption that excuses nothing"})
    producers = [
        record
        for record in by_kind.get("response", ())
        if record.get("disposition") == "producer" and not _excused(record, record.get("exempt") or ())
    ]
    return problems, producers


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput"):
        return
    problems, producers = aggregate(os.environ["TSA_CONFORMANCE_DIR"])
    cells = {}
    for record in producers:
        transport = "compact" if record["transport"] == "compact" else record["where"]
        cell = cells.setdefault(f"{record['tool']} {record['command']}", {}).setdefault(record["status"], {})
        tests = cell.setdefault(transport, [])
        if len(tests) < 3 and record["test"] not in tests:
            tests.append(record["test"])
    summary = {"producer_responses": len(producers), "problems": problems, "cells": dict(sorted(cells.items()))}
    Path(os.environ["TSA_CONFORMANCE_DIR"], "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"tsa-cli conformance: {len(producers)} producer responses, {len(problems)} problems "
            f"({os.environ['TSA_CONFORMANCE_DIR']})"
        )
        for item in problems[:20]:
            reporter.write_line(f"  {item['command']}: {item['problem']} [{item['test']}]")
    if os.environ.get("TSA_CONFORMANCE_STRICT") == "1" and problems:
        session.exitstatus = 1
