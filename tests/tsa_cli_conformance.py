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

Records go to TSA_CONFORMANCE_DIR, shared by xdist workers and children. Problems fail by default.
TSA_CONFORMANCE_STRICT=0 gives a non-qualifying report and is refused in release mode. A test that renders an invalid response, or stops a CLI
child, on purpose is marked `tsa_cli_nonconforming("<command>", ...)`: only those commands' problems are excused,
excused responses never count as coverage, and a marker that excuses nothing is itself a problem.

Supported children: `subprocess.Popen` (and so `run`, `check_output`) with argv as a list or a shell string, whose
first word is a console script (`ai4ts-cli`, `pypots-cli`, `agentictsa`) or a Python interpreter running `-c` code
that imports a CLI module or runs a CLI module with -m, with the adapter's actual machine options.
A registered child must provide binary stdout; text-mode translation loses the original bytes.
"""

import ast
import hashlib
import importlib
import importlib.abc
import inspect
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
CLI_MODULES = PACKAGES | {f"{package}.cli" for package in PACKAGES} | {"pypots.cli.pypots_cli"}
TOOLS = {"ai4ts": "ai4ts-cli", "pypots": "pypots-cli", "agentictsa": "agentictsa"}
ROOTS = {"ai4ts-cli": ("ai4ts.cli", "cli"), "pypots-cli": ("pypots.cli.pypots_cli", "cli"),
         "agentictsa": ("agentictsa.cli", "cli")}  # fmt: skip
SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
CHILD = Path(__file__).resolve().parent / "tsa_cli_child" / "site"
CHILD_ID = None  # set once by sitecustomize in a registered CLI process
EXEMPT = "TSA_CONFORMANCE_EXEMPT"
STRICT = "TSA_CONFORMANCE_STRICT"
RELEASE = "TSA_CONFORMANCE_RELEASE"
RUN_ID = "TSA_CONFORMANCE_RUN_ID"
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


def payload_problems(core, registry, document, disposition, *, production=False):
    """Problems of a finished DOCUMENT's marker and data against the REGISTRY that finished it."""
    marked = "payloads" in document
    if disposition != "producer":
        return [f"payload: a {disposition} response carries a marker"] if marked else []
    generation = core.payload_generation(registry, document["command"])
    if generation is None:
        if production and os.environ.get(RELEASE) == "1":
            return ["payload: an inactive command emitted a production response in release mode"]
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


def _record(core, document, text, code, where, detail_output, bound):
    entry = _finished.pop(id(document), None)
    disposition, problems = ("helper", []) if entry is None or entry[0] is not document else entry[1:]
    if _fallback(document):
        disposition = "fallback"
    problems = [*problems, *transport_problems(core, document, text, code, detail_output)]
    lint = [f"{where}: {item}" for where, note in _notes(document) for item in core.note_command_lint(note)]
    try:
        shown = json.loads(text)
    except ValueError:  # the transport check records why it is not a usable response
        shown = {}
    shown = shown if isinstance(shown, dict) else {}
    _write(
        {
            "kind": "response",
            "where": where,
            "id": CHILD_ID if where == "child" else None,
            "tool": document.get("tool"),
            "command": document.get("command"),
            "status": document.get("status"),
            "stage": document["data"].get("stage") if isinstance(document.get("data"), dict) else None,
            "disposition": disposition,
            "transport": "compact" if shown.get("complete") is False else "full",
            "detail": "detail" in shown and not any(p.startswith("transport:") for p in problems),
            "bound": bound,
            "case": os.environ.get("TSA_MATRIX_CASE"),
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
            production = False
            if (
                os.environ.get(RELEASE) == "1"
                and disposition == "producer"
                and document["tool"] in ROOTS
                and core.payload_generation(registry, document["command"]) is None
            ):
                production = _production_leaf(document["tool"], document["command"])
                # Only an in-process test may register a temporary leaf; a CLI child always answers as a producer,
                # so the command its argv runs is still checked.
                if not production and where == "process":
                    disposition = "helper"
            problems = payload_problems(core, registry, document, disposition, production=production)
        except Exception as error:  # noqa: BLE001 - an instrumentation failure is itself a finding
            disposition, problems = "producer", [f"instrumentation: {type(error).__name__}: {error}"]
        _finished[id(document)] = (document, disposition, problems)
        return document

    def checked_render(document, *args, **kwargs):
        text, code = render(document, *args, **kwargs)
        try:
            _record(
                core, document, text, code, where, kwargs.get("detail_output"), kwargs.get("bound", core.DEFAULT_BOUND)
            )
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


def _package_for_code(source):
    """A static CLI import, not a string, comment, plain package import or unrelated module."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    packages = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [name.name for name in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module, *(f"{node.module}.{name.name}" for name in node.names)]
        else:
            continue
        for module in modules:
            package, _, submodule = module.partition(".")
            if package in PACKAGES and (submodule == "cli" or submodule.startswith("cli.")):
                packages.add(package)
    if len(packages) > 1:
        raise ValueError("a machine child must identify one CLI with an unambiguous import or entry point")
    return next(iter(packages), None)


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
    while rest and rest[0].startswith("-"):
        flag = rest[0]
        if flag[:2] in {"-m", "-c"}:
            if len(flag) > 2:
                rest = [flag[:2], flag[2:], *rest[1:]]
            break
        rest = rest[2:] if flag in ("-W", "-X") else rest[1:]
    if len(rest) < 2 or rest[0] not in ("-c", "-m"):
        return None
    if rest[0] == "-c":
        package = _package_for_code(rest[1])
    else:
        package = rest[1].split(".")[0] if rest[1] in CLI_MODULES else None
    return (TOOLS[package], rest[2:]) if package in TOOLS else None


def _machine(words, *, tool=None, root=None):
    """Identify actual machine options using passive Click metadata, not sibling adapter internals."""
    options = words[: words.index("--")] if "--" in words else words
    ai4ts_root = any(cls.__module__ == "ai4ts.cli.agent_contract" for cls in type(root).__mro__)
    if tool != "ai4ts-cli" and not ai4ts_root:
        return "--json" in options or any(
            word.startswith("--detail-output=") or (word == "--detail-output" and index + 1 < len(options))
            for index, word in enumerate(options)
        )

    switches = {"--json", "--detail-output", "--record-output"}
    if not any(word.partition("=")[0] in switches for word in words):
        return False
    import click

    if root is None:
        module, attribute = ROOTS["ai4ts-cli"]
        root = getattr(importlib.import_module(module), attribute)
    node = root
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if word == "--":
            if not isinstance(node, click.Group) or index == len(words) or words[index] not in node.commands:
                return False
            # The terminator protects the group command name, not that child's options.
            node = node.commands[words[index]]
            index += 1
            continue
        name, equal, _ = word.partition("=")
        if name in switches:
            return True
        option = next(
            (
                param
                for param in node.params
                if isinstance(param, click.Option) and name in (*param.opts, *param.secondary_opts)
            ),
            None,
        )
        if option is not None and not (option.is_flag or option.count):
            index += option.nargs - bool(equal)
        elif isinstance(node, click.Group) and word in node.commands:
            node = node.commands[word]
    return False


def cli_child(args):
    """Whether ARGS start one of the three CLIs in machine mode (see the module docstring)."""
    found = _invocation(args)
    return found is not None and _machine(found[1], tool=found[0])


def command_of(args):
    """The command path that ARGS run, as its response names it; None when they name no leaf command."""
    return _resolve_leaf(args)[0]


def _production_leaf(tool, command):
    """An actual adapter leaf, not a temporary command a test registered on its root."""
    if not command:
        return False
    path, node = _resolve_leaf([tool, *command.split()])
    if path != command or node is None or node.callback is None:
        return False
    module = inspect.getmodule(inspect.unwrap(node.callback))
    package = ROOTS[tool][0].split(".", 1)[0]
    return module is not None and module.__name__.split(".", 1)[0] == package


def _resolve_leaf(args):
    """Return the typed path and registered Click leaf without invoking parser callbacks."""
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
                    return None, None
            elif word.startswith("-"):
                name, inline, _ = word.partition("=")
                option = options.get(name)
                if option and not (option.is_flag or option.count):
                    for _ in range(option.nargs - bool(inline)):  # an inline value is the first of nargs
                        next(tokens, None)
                continue
            found = node.get_command(ctx, word)
            if found is None:
                return None, None
            path.append(word)  # Click names a context by the word that resolved it
            node, ctx = found, click.Context(found, info_name=word, parent=ctx)
            break
        else:
            return None, None
    return (" ".join(path), node) if path else (None, None)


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
            env[RELEASE] = os.environ.get(RELEASE, "")
            env["TSA_MATRIX_CASE"] = os.environ.get("TSA_MATRIX_CASE", "")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(CHILD), env.get("PYTHONPATH", "")]))
            kwargs["env"] = env
            self._tsa_conformance_id = correlation
            _write({"kind": "expected", "id": correlation, "argv": _words(args), "test": _test(), "exempt": _exempt()})
            if not CHILD_ID and _matrix_witness():
                from tsa_cli_matrix import observed

                observed(correlation)
        original_init(self, args, *rest, **kwargs)

    def communicate(self, *args, **kwargs):
        stdout, stderr = original_communicate(self, *args, **kwargs)
        if getattr(self, "_tsa_conformance_id", None) and self.returncode is not None:
            data = stdout if isinstance(stdout, bytes) else None
            _write({"kind": "transport", "id": self._tsa_conformance_id, "captured": data is not None,
                    "decoded": isinstance(stdout, str), "stdout_sha256": _sha256(data) if data is not None else None, "code": self.returncode})  # fmt: skip
        return stdout, stderr

    subprocess.Popen.__init__, subprocess.Popen.communicate = __init__, communicate


def _matrix_witness():
    case = os.environ.get("TSA_MATRIX_CASE", "")
    return case and not case.startswith("!")


def _contract_root(cli):
    return any(klass.__name__ == "ContractGroup" for klass in type(cli).__mro__)


def runner_problems(cli, args, stdout, exit_code, rendered, standalone=True):
    """Problems of one CliRunner invocation of CLI with ARGS, given what it RENDERED: [(stdout sha256, exit code)]."""
    if not _contract_root(cli):
        return []
    words = shlex.split(args) if isinstance(args, str) else [str(word) for word in args or ()]
    if not rendered:
        return ["transport: a machine invocation rendered no response"] if _machine(words, root=cli) else []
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
        if rendered and _matrix_witness() and _contract_root(cli):
            from tsa_cli_matrix import observed

            observed((os.getpid(), len(_rendered) - 1))
        for problem in runner_problems(cli, args, result.stdout_bytes, result.exit_code, rendered, standalone):
            _write({"kind": "runner", "pid": os.getpid(), "render": len(_rendered) - 1 if rendered else None,
                    "test": _test(), "exempt": _exempt(), "problem": problem})  # fmt: skip
        return result

    CliRunner.invoke = invoke


def _mode():
    import pytest

    strict, release = os.environ.get(STRICT, "1"), os.environ.get(RELEASE) == "1"
    if strict not in {"0", "1"}:
        raise pytest.UsageError(f"{STRICT} must be 0 or 1")
    if release and strict != "1":
        raise pytest.UsageError("release conformance requires strict mode, not report-only")
    return "release-strict" if release else "strict" if strict == "1" else "report-only"


def pytest_configure(config):
    _mode()
    config.addinivalue_line(
        "markers",
        "tsa_cli_nonconforming(*commands): the test renders an invalid response of, or stops a CLI child running, "
        "these commands on purpose",
    )
    if not os.environ.get(RUN_ID):
        os.environ[RUN_ID] = uuid.uuid4().hex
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


def _resolved(record):
    """A registered child's typed path, independently of the response or option values."""
    try:
        tool, _ = _invocation(record["argv"])
        return tool, command_of(record["argv"])
    except Exception:  # noqa: BLE001 - the unresolved identity is reported, not waived
        return None, None


def _digest(value):
    return isinstance(value, str) and SHA256(value) is not None


def _capture_shape(kind, record):
    if kind == "transport":
        return (
            type(record["captured"]) is bool
            and type(record["code"]) is int
            and (_digest(record["stdout_sha256"]) if record["captured"] else record["stdout_sha256"] is None)
        )
    if kind == "response":
        if record["where"] not in ("process", "child"):
            return False
        if not isinstance(record.get("problems"), list) or not all(
            isinstance(problem, str) for problem in record["problems"]
        ):
            return False
        if "disposition" not in record:
            return bool(record["problems"]) and all(p.startswith("instrumentation:") for p in record["problems"])
        return (
            record["disposition"] in ("producer", "control", "helper", "fallback")
            and type(record.get("code")) is int
            and _digest(record.get("stdout_sha256"))
            and record.get("transport") in ("full", "compact")
            and record.get("status") in ("ok", "error", "needs_input")
            and isinstance(record.get("command"), str)
            and isinstance(record.get("tool"), str)
            and ("pid" not in record or type(record["pid"]) is int)
            and ("render" not in record or type(record["render"]) is int)
        )
    if kind == "runner":
        return (
            isinstance(record["problem"], str)
            and type(record["pid"]) is int
            and (record["render"] is None or type(record["render"]) is int)
        )
    return True


def _read_records(directory):
    """Read the journal without silently dropping malformed or unrecognized records."""
    required = {
        "exemption": {"test", "commands"},
        "expected": {"id", "argv", "test"},
        "started": {"id"},
        "response": {"where"},
        "transport": {"id", "captured", "stdout_sha256", "code"},
        "runner": {"pid", "render", "problem"},
    }
    by_kind, problems = {}, []
    for path in sorted(Path(directory).glob("*.jsonl")):
        for number, line in enumerate(path.read_bytes().split(b"\n"), 1):
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                record, issue = None, "invalid capture JSON"
            else:
                kind = record.get("kind") if isinstance(record, dict) else None
                if not isinstance(kind, str) or kind not in required:
                    issue = "unknown record kind"
                elif (
                    not required[kind] <= record.keys()
                    or (
                        kind in {"expected", "started", "transport"}
                        and (not isinstance(record["id"], str) or not record["id"])
                    )
                    or (
                        kind == "expected"
                        and (
                            not isinstance(record["argv"], list)
                            or not record["argv"]
                            or any(not isinstance(word, str) for word in record["argv"])
                        )
                    )
                    or (kind == "response" and record.get("id") is not None and not isinstance(record["id"], str))
                    or not _capture_shape(kind, record)
                    or (
                        kind == "exemption"
                        and (
                            not isinstance(record["test"], str)
                            or not isinstance(record["commands"], list)
                            or any(not isinstance(word, str) or not word.strip() for word in record["commands"])
                        )
                    )
                ):
                    issue = f"malformed {kind} capture record"
                else:
                    by_kind.setdefault(kind, []).append(record)
                    continue
            problems.append({"test": None, "command": None, "problem": f"{issue} ({path.name}:{number})"})
    return by_kind, problems


def aggregate(directory):
    """(problems, producers): all problems, and only unwaived, fully matched producer responses."""
    by_kind, problems = _read_records(directory)
    waivers, used, invalid = set(), set(), set()
    for record in by_kind.get("exemption", ()):
        for command in record["commands"]:
            key = record["test"], command
            if key in waivers:
                problems.append({"test": key[0], "command": key[1], "problem": "an exemption was declared twice"})
            waivers.add(key)

    def report(record, problem, *, owner=None, command=None, waivable=True):
        invalid.add(id(record))
        owner = owner if owner is not None else record
        test = owner.get("test")
        command = command if command is not None or "argv" in owner else record.get("command")
        key = test, command
        if waivable and key in waivers and command in (owner.get("exempt") or ()):
            used.add(key)
        else:
            problems.append({"test": test, "command": command, "problem": problem})

    expected, repeated = {}, set()
    for record in by_kind.get("expected", ()):
        correlation = record["id"]
        if correlation in expected:
            report(record, "child: a registration repeats", waivable=False)
            repeated.add(correlation)
        expected.setdefault(correlation, record)
    identities = {key: _resolved(record) for key, record in expected.items()}
    started, transports, responses, renders = {}, {}, {}, {}
    for kind, table in (("started", started), ("transport", transports)):
        for record in by_kind.get(kind, ()):
            table.setdefault(record["id"], []).append(record)
    for record in by_kind.get("response", ()):
        correlation = record.get("id")
        owner = expected.get(correlation)
        command = identities.get(correlation, (None, None))[1]
        for problem in record.get("problems", ()):
            report(
                record,
                str(problem),
                owner=owner,
                command=command,
                waivable=isinstance(problem, str) and not problem.startswith("instrumentation:"),
            )
        if correlation:
            responses.setdefault(correlation, []).append(record)
        elif record["where"] == "child":
            report(record, "child: response has no registration ID", waivable=False)
        elif "render" in record:
            key = record.get("pid"), record["render"]
            if key in renders:
                report(renders[key], "transport: a render identity repeats", waivable=False)
                invalid.add(id(record))
            else:
                renders[key] = record
    for record in by_kind.get("runner", ()):
        report(renders.get((record.get("pid"), record.get("render")), record), record["problem"])
    for correlation, record in expected.items():
        start, result, transport = (table.get(correlation, []) for table in (started, responses, transports))
        tool, named = identities[correlation]
        if tool is None:
            report(record, "instrumentation: the registered CLI is unresolved", waivable=False)
            invalid.update(id(item) for item in result)
        for name, found in (("start", start), ("response", result), ("transport", transport)):
            if len(found) != 1:
                report(
                    record,
                    f"child: {len(found)} {name} records for {' '.join(record['argv'][:6])}",
                    command=named,
                    waivable=not found,
                )
                invalid.update(id(item) for item in result)
        if correlation in repeated:
            invalid.update(id(item) for item in result)
        if len(result) != 1 or len(transport) != 1:
            continue
        response, sent = result[0], transport[0]
        if sent.get("decoded"):
            report(response, "child: decoded stdout cannot attest to the original bytes", waivable=False)
        elif not sent["captured"]:
            report(
                response,
                "child: its stdout was not captured, so its response cannot be checked",
                owner=record,
                command=named,
            )
        elif sent["stdout_sha256"] != response.get("stdout_sha256"):
            report(response, "child: the stdout received is not the rendered response", owner=record, command=named)
        if sent["code"] != response.get("code"):
            report(response, "child: the exit code received is not the response's", owner=record, command=named)
        if response.get("disposition") == "producer" and (response.get("tool"), response.get("command")) != (
            tool,
            named,
        ):
            report(
                response,
                f"child: the response names {response.get('command')}; the argv runs {named}",
                owner=record,
                command=named,
                waivable=False,
            )
    for table, name in ((started, "start"), (responses, "response"), (transports, "transport")):
        for correlation in sorted(table.keys() - expected.keys()):
            for record in table[correlation]:
                report(record, f"child: a {name} record without a registration", waivable=False)
    for test, command in sorted(waivers - used):
        problems.append({"test": test, "command": command, "problem": "an exemption that excuses nothing"})
    producers = [
        record
        for record in by_kind.get("response", ())
        if record.get("disposition") == "producer"
        and id(record) not in invalid
        and (
            (record.get("test"), record.get("command")) not in waivers
            or record.get("command") not in (record.get("exempt") or ())
        )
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
    mode = _mode()
    coverage = None
    if mode == "release-strict":
        from golden_index import release_problems
        from tsa_cli_matrix import verify

        coverage = verify(session, producers, problems)
        try:
            golden_errors = release_problems(os.environ["TSA_CONFORMANCE_DIR"], os.environ[RUN_ID])
        except (OSError, ValueError, KeyError, TypeError) as error:
            golden_errors = [f"could not verify the golden evidence: {error}"]
        problems.extend(
            {"test": None, "command": None, "problem": f"golden index: {message}"} for message in golden_errors
        )
    if problems and mode != "report-only" and not session.exitstatus:
        session.exitstatus = 1
    summary = {
        "run_id": os.environ.get(RUN_ID),
        "mode": mode,
        "pytest_exit": int(session.exitstatus),
        "producer_responses": len(producers),
        "problems": problems,
        "cells": dict(sorted(cells.items())),
        **({"coverage": coverage} if mode == "release-strict" else {}),
    }
    out = _out() / "summary.json"
    pending = out.with_suffix(".pending")
    pending.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    pending.replace(out)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"tsa-cli conformance: {len(producers)} producer responses, {len(problems)} problems "
            f"({os.environ['TSA_CONFORMANCE_DIR']})"
        )
        for item in problems[:20]:
            reporter.write_line(f"  {item['command']}: {item['problem']} [{item['test']}]")
