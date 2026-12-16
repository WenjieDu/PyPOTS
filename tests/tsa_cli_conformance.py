"""Check every tsa-cli/1 response a test run renders, and the stdout that carries it (round 8 §11).

This file and tsa_cli_child/site/sitecustomize.py are identical in AI4TS, PyPOTS and AgenticTSA. A conftest.py imports
the pytest hooks below.

- **Payload.** `core.finish` is wrapped: a producer's response of an active command is checked against the registry
  that finished it, as a reader and strictly, with its marker; a control or fallback response must carry no marker.
- **Transport.** `core.render` is wrapped: the rendered text must be one valid document whose full response (from its
  detail file when there is one) equals the finished document; the only difference allowed is the one warning that
  says the detail file could not be written. In process, the stdout and exit code of each `CliRunner.invoke` of a
  contract root must be exactly those of the last document it rendered (a mocked child renders before the command it
  serves), and a machine invocation must render one. For a CLI child, the parent registers the invocation before
  launch; the child writes a start record and its response; the parent records the stdout and exit code it received
  through `Popen.communicate`, and stdout must be captured.
- **Aggregation.** At session end the controller matches every registration with exactly one start, one response and
  one transport record, checks that the response names the command its argv runs, and reports unmatched, duplicated
  and disagreeing records. Only a producer response without any problem counts as coverage.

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
import importlib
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
CLI_CODE = re.compile(r"\b(?:(ai4ts)\.cli|(pypots)\.cli|(agentictsa)\.cli|from (agentictsa) import)\b")
TOOLS = {"ai4ts": "ai4ts-cli", "pypots": "pypots-cli", "agentictsa": "agentictsa"}
ROOTS = {"ai4ts-cli": ("ai4ts.cli", "cli"), "pypots-cli": ("pypots.cli.pypots_cli", "cli"),
         "agentictsa": ("agentictsa.cli", "cli")}  # fmt: skip
MACHINE_OPTIONS = {"--json", "--detail-output", "--record-output"}
CHILD = Path(__file__).resolve().parent / "tsa_cli_child" / "site"
CHILD_ID = None  # set once by sitecustomize in a registered CLI process
EXEMPT = "TSA_CONFORMANCE_EXEMPT"
_finished = {}  # id(document) -> (document, disposition, problems), from finish to render
_rendered = []  # (stdout sha256, exit code) of each render in this process, for CliRunner.invoke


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


def _stdout_sha256(text):
    return _sha256((text + "\n").encode("utf-8"))  # click.echo ends the document with a newline


def _fallback(document):
    diagnostics = document.get("diagnostics")
    return isinstance(diagnostics, list) and any(
        isinstance(item, dict) and item.get("reason") == "RESPONSE_CONSTRUCTION_FAILED" for item in diagnostics
    )


def _notes(document):
    """(where, text) of every display note in DOCUMENT's data, public or unstable: moving a note does not hide it."""
    data = document.get("data") if isinstance(document.get("data"), dict) else {}
    unstable = data.get("unstable") if isinstance(data.get("unstable"), dict) else {}
    for prefix, notes in (("data.notes", data.get("notes")), ("data.unstable.notes", unstable.get("notes"))):
        for index, note in enumerate(notes if isinstance(notes, list) else []):
            if isinstance(note, dict) and isinstance(note.get("text"), str):
                yield f"{prefix}[{index}].text", note["text"]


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
    problems += [
        f"payload (producer): {where}: {item}"
        for where, text in _notes(document)
        for item in core.note_command_problems(text)
    ]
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


def transport_problems(core, document, text, code, detail_output=None):
    """Problems of the stdout TEXT and exit CODE rendered from a finished DOCUMENT."""
    try:
        shown = json.loads(text)
    except ValueError:
        return ["transport: stdout is not one JSON document"]
    problems = [f"transport: {item}" for item in core.check(shown)]
    if code != core.exit_code(document["diagnostics"]):
        problems.append("transport: the exit code disagrees with the diagnostics")
    try:
        full = core.load_child(text, detail_output)
    except ValueError as error:
        return [*problems, f"transport: {error}"]
    # What the full response may be: the finished document, or, without a detail locator, render's fallback, which
    # adds one new warning that the detail file could not be written. A requested detail file needs that warning.
    fields = core.reason_fields({"origin": document["tool"], "reasons": {}}, "DETAIL_WRITE_FAILED")
    allowed = [] if detail_output and "detail" not in shown else [core.encode(document)]
    if "detail" not in shown:
        allowed += [
            core.encode({**document, "diagnostics": core.order([*document["diagnostics"], warning])})
            for item in full["diagnostics"]
            if item.get("reason") == "DETAIL_WRITE_FAILED" and isinstance(item.get("message"), str)
            for warning in [core.diagnostic(message=item["message"], severity="warning", **fields)]
        ]
    if core.encode(full) not in allowed:
        problems.append("transport: the full response differs from the finished document")
    if shown.get("complete") is False and "payloads" in shown and set(shown["data"]) - {"stage"}:
        problems.append("transport: an active command's compact data keeps stage only")
    return problems


def _record(core, document, text, code, where, detail_output):
    entry = _finished.pop(id(document), None)
    disposition, problems = ("helper", []) if entry is None or entry[0] is not document else entry[1:]
    if _fallback(document):
        disposition = "fallback"
    problems = [*problems, *transport_problems(core, document, text, code, detail_output)]
    lint = [f"{where}: {item}" for where, note in _notes(document) for item in core.note_command_lint(note)]
    _write(
        {
            "kind": "response",
            "where": where,
            "id": CHILD_ID if where == "child" else None,
            "tool": document.get("tool"),
            "command": document.get("command"),
            "status": document.get("status"),
            "disposition": disposition,
            "transport": "compact" if '"complete":false' in text else "full",
            "stdout_sha256": _stdout_sha256(text),
            "code": code,
            "pid": os.getpid(),
            "render": len(_rendered),
            "test": _test(),
            "exempt": _exempt(),
            "problems": problems,
            **({"notes_lint": lint} if lint else {}),  # for review only; never a problem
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
            _record(core, document, text, code, where, kwargs.get("detail_output"))
        except Exception as error:  # noqa: BLE001 - an instrumentation failure is itself a finding
            _write({"kind": "response", "where": where, "id": CHILD_ID,
                    "test": _test(), "exempt": _exempt(),
                    "problems": [f"instrumentation: {type(error).__name__}: {error}"]})  # fmt: skip
        _rendered.append((_stdout_sha256(text), code))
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
            wrap(module, "child" if CHILD_ID else "process")

        spec.loader.exec_module = exec_module
        return spec


def install():
    """Capture responses and register further CLI launches in both pytest and instrumented children."""
    if any(isinstance(finder, _Hook) for finder in sys.meta_path):
        return
    for name in CORES & set(sys.modules):
        wrap(sys.modules[name], "child" if CHILD_ID else "process")
    sys.meta_path.insert(0, _Hook())
    _register_children()


def _words(args):
    return [os.fsdecode(word) for word in args] if isinstance(args, (list, tuple)) else shlex.split(os.fsdecode(args))


def _invocation(args):
    """(tool, words after the program) when ARGS start one of the three CLIs (see the module docstring), else None."""
    words = _words(args)
    if not words:
        return None
    name, rest = Path(words[0]).name, words[1:]
    if name in CONSOLE_SCRIPTS:
        return name, rest
    if not (name.startswith("python") or words[0] == sys.executable):
        return None
    while rest and rest[0].startswith("-") and rest[0] not in ("-c", "-m"):
        rest = rest[2:] if rest[0] in ("-W", "-X") else rest[1:]
    if len(rest) < 2 or rest[0] not in ("-c", "-m"):
        return None
    if rest[0] == "-c":
        match = CLI_CODE.search(rest[1])
        package = next((group for group in match.groups() if group), None) if match else None
    else:
        package = rest[1].split(".")[0]
    return (TOOLS[package], rest[2:]) if package in TOOLS else None


def cli_child(args):
    """Whether ARGS start one of the three CLIs in machine mode (see the module docstring)."""
    found = _invocation(args)
    return found is not None and _machine(found[1])


def _machine(words):
    options = words[: words.index("--")] if "--" in words else words
    return any(str(option).split("=", 1)[0] in MACHINE_OPTIONS for option in options)


def command_of(args):
    """The command path that ARGS run, as its response names it; None when they name no leaf command."""
    import click

    tool, words = _invocation(args)
    module, attribute = ROOTS[tool]
    node = getattr(importlib.import_module(module), attribute)
    ctx, path = click.Context(node), []
    tokens = iter(words)
    while isinstance(node, click.Group):
        options = {
            name: param
            for param in node.params
            if isinstance(param, click.Option)
            for name in (*param.opts, *param.secondary_opts)
        }
        for word in tokens:
            if word == "--":
                # A group's options end here; its command is the next word, and the command parses its own options.
                if (word := next(tokens, None)) is None:
                    return None
            elif word.startswith("-"):
                name, inline, _ = word.partition("=")
                option = options.get(name)
                if option and not (option.is_flag or option.count):
                    for _ in range(option.nargs - bool(inline)):  # an inline value is the first of nargs
                        next(tokens, None)
                continue
            found = node.get_command(ctx, word)
            if found is None:
                return None
            path.append(word)  # Click names a context by the word that resolved it
            node, ctx = found, click.Context(found, info_name=word, parent=ctx)
            break
        else:
            return None
    return " ".join(path) if path else None


def _register_children():
    original_init, original_communicate = subprocess.Popen.__init__, subprocess.Popen.communicate

    def __init__(self, args, *rest, **kwargs):
        self._tsa_conformance_id = None
        if cli_child(args):
            correlation = uuid.uuid4().hex
            env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
            env.update(TSA_CONFORMANCE_ID=correlation, TSA_CONFORMANCE_DIR=os.environ["TSA_CONFORMANCE_DIR"])
            env["PYTEST_CURRENT_TEST"] = os.environ.get("PYTEST_CURRENT_TEST", "")
            env[EXEMPT] = os.environ.get(EXEMPT, "[]")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(CHILD), env.get("PYTHONPATH", "")]))
            kwargs["env"] = env
            self._tsa_conformance_id = correlation
            _write({"kind": "expected", "id": correlation, "argv": _words(args), "test": _test(), "exempt": _exempt()})
        original_init(self, args, *rest, **kwargs)

    def communicate(self, *args, **kwargs):
        stdout, stderr = original_communicate(self, *args, **kwargs)
        if getattr(self, "_tsa_conformance_id", None) and self.returncode is not None:
            data = stdout.encode("utf-8") if isinstance(stdout, str) else stdout
            _write({"kind": "transport", "id": self._tsa_conformance_id, "captured": data is not None,
                    "stdout_sha256": _sha256(data) if data is not None else None, "code": self.returncode})  # fmt: skip
        return stdout, stderr

    subprocess.Popen.__init__, subprocess.Popen.communicate = __init__, communicate


def runner_problems(cli, args, stdout, exit_code, rendered, standalone=True):
    """Problems of one CliRunner invocation of CLI with ARGS, given what it RENDERED: [(stdout sha256, exit code)]."""
    if not any(klass.__name__ == "ContractGroup" for klass in type(cli).__mro__):
        return []
    words = shlex.split(args) if isinstance(args, str) else [str(word) for word in args or ()]
    if not rendered:
        return ["transport: a machine invocation rendered no response"] if _machine(words) else []
    problems = []
    if _sha256(stdout) != rendered[-1][0]:
        problems.append("transport: stdout is not exactly the rendered response")
    if standalone and exit_code != rendered[-1][1]:
        problems.append("transport: the exit code is not the rendered response's")
    return problems


def _check_runner():
    """Each in-process CliRunner invocation of a contract root ends with exactly the response it rendered last."""
    from click.testing import CliRunner

    original = CliRunner.invoke

    def invoke(self, cli, args=None, *rest, **kwargs):
        start = len(_rendered)
        result = original(self, cli, args, *rest, **kwargs)
        rendered = _rendered[start:]
        standalone = kwargs.get("standalone_mode", True)
        for problem in runner_problems(cli, args, result.stdout_bytes, result.exit_code, rendered, standalone):
            _write({"kind": "runner", "pid": os.getpid(), "render": len(_rendered) - 1 if rendered else None,
                    "test": _test(), "exempt": _exempt(), "problem": problem})  # fmt: skip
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
    """(problems, producers): every problem as {"test", "command", "problem"}, and the producer responses that count."""
    records = [
        json.loads(line)
        for path in sorted(Path(directory).glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    by_kind = {}
    for record in records:
        by_kind.setdefault(record.get("kind"), []).append(record)
    problems, used, invalid = [], set(), set()

    def report(record, problem):
        invalid.add(id(record))  # a response with a problem never counts as coverage, excused or not
        if _excused(record, record.get("exempt") or ()):
            used.add(record.get("test"))
            return
        problems.append({"test": record.get("test"), "command": record.get("command"), "problem": problem})

    expected, repeated = {}, set()
    for record in by_kind.get("expected", ()):
        if record["id"] in expected:
            report(record, "child: a registration repeats")
            repeated.add(record["id"])
        expected.setdefault(record["id"], record)
    started, transports, responses, renders = {}, {}, {}, {}
    for kind, table in (("started", started), ("transport", transports)):
        for record in by_kind.get(kind, ()):
            table.setdefault(record["id"], []).append(record)
    for record in by_kind.get("response", ()):
        for problem in record.get("problems", ()):
            report(record, problem)
        if record.get("id"):
            responses.setdefault(record["id"], []).append(record)
        elif "render" in record:
            renders[(record.get("pid"), record["render"])] = record
    for record in by_kind.get("runner", ()):
        report(renders.get((record.get("pid"), record.get("render")), record), record["problem"])
    for correlation, record in expected.items():
        start, result, transport = (table.get(correlation, []) for table in (started, responses, transports))
        for name, found in (("start", start), ("response", result), ("transport", transport)):
            if len(found) != 1:
                report(record, f"child: {len(found)} {name} records for {' '.join(record['argv'][:6])}")
                invalid.update(id(item) for item in result)
        if correlation in repeated:
            invalid.update(id(item) for item in result)
        if len(result) != 1 or len(transport) != 1:
            continue
        response, sent = result[0], transport[0]
        if not sent["captured"]:
            report(response, "child: its stdout was not captured, so its response cannot be checked")
        elif sent["stdout_sha256"] != response["stdout_sha256"]:
            report(response, "child: the stdout received is not the rendered response")
        if sent["code"] != response["code"]:
            report(response, "child: the exit code received is not the response's")
        if response.get("disposition") == "producer":
            try:
                tool, named = _invocation(record["argv"])[0], command_of(record["argv"])
            except Exception as error:  # noqa: BLE001 - an instrumentation failure is itself a finding
                report(response, f"instrumentation: the command of the argv is unknown ({type(error).__name__})")
            else:
                if (response.get("tool"), response.get("command")) != (tool, named):
                    report(response, f"child: the response names {response.get('command')}; the argv runs {named}")
    for table, name in ((started, "start"), (responses, "response"), (transports, "transport")):
        for correlation in table.keys() - expected.keys():
            invalid.update(id(item) for item in table[correlation])
            problems.append({"test": table[correlation][0].get("test"), "command": None,
                             "problem": f"child: a {name} record without a registration"})  # fmt: skip
    for record in by_kind.get("exemption", ()):
        if record["test"] not in used:
            problems.append({"test": record["test"], "command": None, "problem": "an exemption that excuses nothing"})
    producers = [
        record
        for record in by_kind.get("response", ())
        if record.get("disposition") == "producer"
        and id(record) not in invalid
        and not _excused(record, record.get("exempt") or ())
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
