"""The tsa-cli/1 conformance hooks themselves (round 8 §11); identical in AI4TS, PyPOTS and AgenticTSA."""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import click
import pytest
import tsa_cli_conformance as hooks

ROOT = Path(__file__).resolve().parents[1]
OWN = next(
    (package, cli)
    for package, cli in (("ai4ts", "ai4ts.cli"), ("pypots", "pypots.cli.pypots_cli"), ("agentictsa", "agentictsa.cli"))
    if (ROOT / package).is_dir() or (ROOT / "src" / package).is_dir()
)
CORE = import_module(
    {"ai4ts": "ai4ts", "pypots": "pypots.utils", "agentictsa": "agentictsa.core"}[OWN[0]] + ".tsa_cli_core"
)
OUTCOME = {"type": "object", "properties": {"rows": {"type": "integer", "unit": "rows"}}, "required": ["rows"]}
REGISTRY = {"origin": "t", "generation": 1, "commands": {
    "x": {"outcomes": {"ok": OUTCOME, "error": {"type": "object", "properties": {"rows": OUTCOME["properties"]["rows"]}}}},
}}  # fmt: skip


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["ai4ts-cli", "version", "--json"], True),
        (["/usr/bin/pypots-cli", "backtest", "status", "--detail-output", "d.json"], True),
        ([sys.executable, "-B", "-c", "from agentictsa.cli import main; main()", "status", "--json"], True),
        ([sys.executable, "-W", "ignore", "-m", "ai4ts.cli", "data", "inspect", "--json"], True),
        ("agentictsa status x --json", True),
        (["/tmp/agentictsa-env/bin/python", "worker.py", "--json"], False),
        ([sys.executable, "-c", "import json", "--json"], False),
        ([sys.executable, "-cfrom ai4ts.cli import cli; cli.main()", "version", "--json"], True),
        ([sys.executable, "-mai4ts.cli", "version", "--json"], True),
        ([sys.executable, "-m", "ai4ts.analysis", "--json"], False),
        (["ai4ts-cli", "data", "compose", "--input", "--json"], False),
        (["ai4ts-cli", "--", "version", "--json"], True),
        (["agentictsa", "agents", "--record-output", "x.json"], False),
        (["agentictsa", "agents", "--json=bad"], False),
        (["ai4ts-cli", "version"], False),
        (["ai4ts-cli", "run", "--", "--json"], False),
        (["git", "status"], False),
    ],
)
def test_cli_children_are_recognized_by_entry_point_and_machine_mode(argv, expected):
    assert hooks.cli_child(argv) is expected


def test_ai4ts_inherited_contract_respects_flag_shaped_operands():
    root = pytest.importorskip("ai4ts.cli").cli
    args = ["service", "--session-id", "--json", "absent"]
    assert hooks.runner_problems(root, args, b"", 2, []) == []
    assert hooks.runner_problems(root, [*args, "--json"], b"", 2, []) == [
        "transport: a machine invocation rendered no response"
    ]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ("ai4ts-cli --detail-output data version", "version"),
        ("ai4ts-cli data --detail-output profile inspect x.csv --json", "data inspect"),
        ("ai4ts-cli --json --detail-output=data version", "version"),
        ("agentictsa --detail-output forecast doctor", "doctor"),
        ("pypots-cli --json tune", "tune"),
        ("pypots-cli model describe --json", "model describe"),
        ("ai4ts-cli --unknown version", "version"),
        ("ai4ts-cli -- version", "version"),
        ("ai4ts-cli --json -- version", "version"),
        ("ai4ts-cli data --json -- inspect x.csv", "data inspect"),
        ("pypots-cli --json -- model describe --task imputation", "model describe"),
        ("ai4ts-cli --json --", None),
        ("ai4ts-cli unknown version", None),
    ],
)
def test_command_identity_skips_option_values(argv, expected):
    words = argv.split()
    pytest.importorskip(hooks.ROOTS[words[0]][0])
    assert hooks.command_of(words) == expected


def _no_callback(ctx, param, value):
    raise AssertionError("the walker ran an option callback")


@click.group()
@click.option("--pair", nargs=2, callback=_no_callback)
@click.option("-v", "verbose", count=True, callback=_no_callback)
@click.option("--feature/--no-feature", callback=_no_callback)
def scratch_root(pair, verbose, feature):
    pass


scratch_root.command("leaf")(lambda: None)
scratch_root.command("other")(lambda: None)


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("--pair=first other leaf", "leaf"),
        ("--pair other leaf leaf", "leaf"),
        ("-vv --no-feature leaf", "leaf"),
        ("--feature -- other", "other"),
        ("--pair a b --", None),
    ],
)
def test_the_walker_follows_option_arity_without_callbacks(monkeypatch, words, expected):
    monkeypatch.setitem(hooks.ROOTS, "ai4ts-cli", (__name__, "scratch_root"))
    assert hooks.command_of(["ai4ts-cli", *words.split()]) == expected


def _child_command():
    return {"ai4ts": (["version"], "version"), "agentictsa": (["doctor"], "doctor"),
                     "pypots": (["model", "describe", "--task", "imputation", "--name", "SAITS"], "model describe")}[OWN[0]]  # fmt: skip


@pytest.mark.parametrize("worker", [False, True], ids=["cli", "cli-with-non-cli-grandchild"])
def test_a_child_after_the_option_terminator_keeps_its_command(tmp_path, monkeypatch, worker):
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.delenv(hooks.EXEMPT, raising=False)
    args, command = _child_command()
    script = f"from {OWN[1]} import cli; "
    if worker:
        check = "import os; assert 'TSA_CONFORMANCE_ID' not in os.environ"
        script += f"import subprocess, sys; subprocess.run([sys.executable, '-c', {check!r}], check=True); "
    script += "cli.main()"
    subprocess.run([sys.executable, "-c", script, "--json", "--", *args], capture_output=True, check=True,
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, cwd=tmp_path)  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert (problems, [record["command"] for record in producers]) == ([], [command])


@pytest.mark.parametrize("case", ["valid", "explicit-env", "extra-stdout", "missing-hook"])
def test_nested_cli_has_its_own_capture(tmp_path, monkeypatch, case):
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.setenv(hooks.EXEMPT, '["unrelated"]')
    args, command = _child_command()
    inner = f"from {OWN[1]} import cli; cli.main()"
    flags = []
    if case == "extra-stdout":
        inner = "import atexit; atexit.register(print, 'extra'); " + inner
    if case == "missing-hook":
        flags = ["-S"]
        inner = f"import sys; sys.path[:] = {sys.path!r}; " + inner
    argv = [sys.executable, *flags, "-c", inner, "--json", *args]
    env = {"PYTHONPATH": os.pathsep.join(sys.path)} if case == "explicit-env" else None
    outer = (
        f"from {OWN[1]} import cli; import subprocess, tsa_cli_conformance as hooks; hooks.install(); "
        f"subprocess.run({argv!r}, env={env!r}, check=True, capture_output=True); cli.main()"
    )
    subprocess.run([sys.executable, "-c", outer, "--json", *args], check=True, capture_output=True,
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, cwd=tmp_path)  # fmt: skip
    records = [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.read_text().splitlines()]
    expected = [r["id"] for r in records if r["kind"] == "expected"]
    assert len(expected) == len(set(expected)) == 2
    for record in records:
        if record["kind"] in ("expected", "response"):
            assert record["test"] == hooks._test() and record["exempt"] == ["unrelated"]
    problems, producers = hooks.aggregate(tmp_path)
    if case == "missing-hook":
        assert len(problems) == 2 and any("0 start records" in item["problem"] for item in problems)
    elif case == "extra-stdout":
        assert len(problems) == 1 and "stdout received" in problems[0]["problem"]
    else:
        assert not problems
    assert [r["command"] for r in producers] == [command] * (1 if problems else 2)


@pytest.mark.parametrize("group", [False, True])
def test_child_detail_name_can_be_a_command(tmp_path, group):
    if group and OWN[0] != "ai4ts":
        pytest.skip("AI4TS data group")
    name = {"ai4ts": "data", "pypots": "model", "agentictsa": "forecast"}[OWN[0]]
    command = {"ai4ts": "version", "pypots": "model describe", "agentictsa": "doctor"}[OWN[0]]
    args = ["--detail-output", name, *command.split()]
    if OWN[0] == "pypots":
        args.extend(["--task", "imputation", "--name", "SAITS"])
    if group:
        (tmp_path / "x.csv").write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
        args = ["data", "--detail-output", "profile", "inspect", "x.csv", "--json"]
        name = "profile"
    script = f"from {OWN[1]} import cli; cli.main()"
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert (tmp_path / name).is_file()
    assert CORE.load_child(result.stdout, tmp_path / name)["command"] == ("data inspect" if group else command)


def finished(data, *, payloads=1, status="ok", command="x"):
    return CORE.build("t", command, data=data, payloads=payloads) | {"status": status}


@pytest.mark.parametrize(
    ("document", "disposition", "problem"),
    [
        (finished({"rows": 3, "unstable": {"debug": 4}}), "producer", None),
        (finished({}), "producer", "rows is required"),
        (finished({"rows": 3}, payloads=None), "producer", "not generation 1"),
        (finished({"rows": 3, "unstable": {}}), "producer", "non-empty object"),
        (finished({"rows": 3, "unstable": {"a": 1}}, status="error"), "producer", "never in an error"),
        (finished({"rows": 3, "extra": 1}), "producer", "extra is not declared"),
        (finished({}, payloads=1), "control", "a control response carries a marker"),
        (finished({"a": 1}, payloads=1, command="inactive"), "producer", "inactive command"),
    ],
)
def test_payloads_are_checked_against_the_registry_that_finished_them(document, disposition, problem):
    problems = hooks.payload_problems(CORE, REGISTRY, document, disposition)
    assert problems == [] if problem is None else any(problem in item for item in problems), problems


def test_the_transport_is_checked_against_the_finished_document(tmp_path):
    document = CORE.build("t", "x", data={"stage": "ready", "rows": "r" * 9000}, payloads=1)
    text, code = CORE.render(document, detail_output=str(tmp_path / "d.json"), keep=("stage",))
    assert hooks.transport_problems(CORE, document, text, code) == []
    other = CORE.build("t", "x", data={"stage": "ready", "rows": "s"}, payloads=1)
    assert any("differs" in item for item in hooks.transport_problems(CORE, other, text, code))
    shown = json.loads(text)
    widened = json.dumps({**shown, "data": {"stage": "ready", "rows": "r"}})
    unwritten, code = CORE.render(document, detail_output=str(tmp_path / "missing" / "d.json"))
    assert "DETAIL_WRITE_FAILED" in unwritten and hooks.transport_problems(CORE, document, unwritten, code) == []
    changed = json.loads(unwritten) | {"data": {"stage": "ready", "rows": "other"}}
    assert any("differs" in item for item in hooks.transport_problems(CORE, document, json.dumps(changed), code))
    assert any(
        "stage only" in item or "disagrees" in item for item in hooks.transport_problems(CORE, document, widened, code)
    )
    assert hooks.transport_problems(CORE, document, text + "\nextra", code) == [
        "transport: stdout is not one JSON document"
    ]


@pytest.mark.parametrize("wrong_file", [False, True])
def test_render_hook_checks_the_requested_destination(tmp_path, monkeypatch, wrong_file):
    records = []
    monkeypatch.setattr(hooks, "_write", records.append)
    monkeypatch.setattr(hooks, "_rendered", [])
    original = CORE.write_detail

    def redirect(full, path, **kwargs):
        return original(full, str(tmp_path / "wrong.json"), **kwargs) if wrong_file else None

    monkeypatch.setattr(CORE, "write_detail", redirect)
    CORE.render(finished({"rows": 1}), detail_output=str(tmp_path / "requested.json"))
    problem = "somewhere else" if wrong_file else "no detail file"
    assert any(problem in item for item in records[-1]["problems"])


def test_only_the_exact_detail_failure_warning_is_allowed(tmp_path):
    document = finished({"rows": 1})
    path = str(tmp_path / "missing" / "d.json")
    text, code = CORE.render(document, detail_output=path)
    assert hooks.transport_problems(CORE, document, text, code, path) == []
    shown = json.loads(text)
    shown["diagnostics"][0]["category"] = "INPUT"
    assert hooks.transport_problems(CORE, document, json.dumps(shown), code)


def test_an_earlier_warning_never_stands_for_a_new_requested_detail_file(tmp_path, monkeypatch):
    monkeypatch.setattr(hooks, "_write", lambda record: None)  # these renders are probes, not session responses
    missing = str(tmp_path / "missing" / "d.json")
    warning = json.loads(CORE.render(finished({"rows": 1}), detail_output=missing)[0])["diagnostics"][0]
    document = CORE.build("t", "x", data={"rows": 1}, diagnostics=[warning], payloads=1)
    # A genuine fallback adds its own warning, even one identical to the earlier warning.
    text, code = CORE.render(document, detail_output=missing)
    assert len(json.loads(text)["diagnostics"]) == 2
    assert hooks.transport_problems(CORE, document, text, code, missing) == []
    assert hooks.transport_problems(CORE, document, *CORE.render(document)) == []  # no detail file requested
    monkeypatch.setattr(CORE, "write_detail", lambda full, path=None, **kwargs: None)  # a writer that fails silently
    requested = str(tmp_path / "requested.json")
    text, code = CORE.render(document, detail_output=requested)
    assert "detail" not in json.loads(text) and not Path(requested).exists()
    assert hooks.transport_problems(CORE, document, text, code, requested) == [
        "transport: the full response differs from the finished document"
    ]


def test_transport_preserves_json_types():
    document = finished({"rows": 1})
    assert hooks.transport_problems(CORE, document, CORE.encode(finished({"rows": True})), 0)


def write(directory, *records):
    with (directory / "1.jsonl").open("a", encoding="utf-8") as stream:
        stream.writelines(json.dumps(record) + "\n" for record in records)


def child_records(correlation, *, stdout="a" * 64, code=0, test="t::a", exempt=(), captured=True, command="data plan"):
    return [
        {"kind": "expected", "id": correlation, "argv": ["ai4ts-cli", "data", "plan", "--json"], "test": test,
         "exempt": list(exempt)},
        {"kind": "started", "id": correlation},
        {"kind": "response", "id": correlation, "where": "child", "command": command, "disposition": "producer",
         "stdout_sha256": "a" * 64, "code": 0, "test": test, "exempt": list(exempt), "problems": [], "tool": "ai4ts-cli",
         "status": "ok", "transport": "full"},
        {"kind": "transport", "id": correlation, "captured": captured, "stdout_sha256": stdout if captured else None,
         "code": code},
    ]  # fmt: skip


def test_children_are_matched_exactly(tmp_path):
    write(tmp_path, *child_records("a"))
    assert hooks.aggregate(tmp_path)[0] == []
    write(tmp_path, *child_records("b", stdout="b" * 64, code=2))
    write(tmp_path, *child_records("c")[:1], *child_records("d")[1:], child_records("e")[2])
    write(tmp_path, *child_records("f", captured=False, code=3), *child_records("g", command="data inspect"))
    write(tmp_path, *child_records("h"), child_records("h")[0])
    problems, producers = hooks.aggregate(tmp_path)
    problems = [item["problem"] for item in problems]
    assert problems.count("child: the stdout received is not the rendered response") == 1  # b
    assert problems.count("child: the exit code received is not the response's") == 2  # b, f
    assert sum("0 start records" in item or "0 response records" in item for item in problems) == 2  # c
    assert {"child: a start record without a registration", "child: a response record without a registration",
            "child: a transport record without a registration"} <= set(problems)  # fmt: skip
    assert "child: its stdout was not captured, so its response cannot be checked" in problems  # f
    assert "child: the response names data inspect; the argv runs data plan" in problems  # g
    assert "child: a registration repeats" in problems  # h
    assert [record["id"] for record in producers] == ["a"]  # only a response without any problem counts


def test_an_exemption_excuses_only_its_commands_and_must_be_used(tmp_path):
    write(tmp_path, {"kind": "exemption", "test": "t::a", "commands": ["data plan"]}, *child_records("a", stdout="c" * 64,
          exempt=["data plan"]), {"kind": "exemption", "test": "t::b", "commands": ["data plan"]})  # fmt: skip
    write(tmp_path, {"kind": "response", "id": None, "where": "process", "command": "version", "disposition": "producer", "test": "t::a", "status": "ok", "transport": "full",
                     "tool": "ai4ts-cli", "stdout_sha256": "a" * 64, "code": 0,
                     "exempt": ["data plan"], "problems": ["transport: bad"]},
          {"kind": "response", "id": None, "where": "process", "command": "version", "disposition": "producer", "test": "t::a", "status": "ok", "transport": "full",
                     "tool": "ai4ts-cli", "stdout_sha256": "a" * 64, "code": 0,
           "exempt": ["data plan"], "problems": []})  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert [(item["test"], item["problem"]) for item in problems] == [
        ("t::a", "transport: bad"),
        ("t::b", "an exemption that excuses nothing"),
    ]
    # Excused responses and responses with a problem never count as coverage.
    assert [(record["command"], record["problems"]) for record in producers] == [("version", [])]


def run_child(tmp_path, monkeypatch, code, *flags, env=None, stdout=subprocess.PIPE):
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.delenv(hooks.EXEMPT, raising=False)
    script = f"from {OWN[1]} import cli; {code}"
    env = env or {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, *flags, "-c", script, "version", "--json"], stdout=stdout, stderr=subprocess.PIPE,
                   check=False, env=env, cwd=ROOT)  # fmt: skip
    return [item["problem"] for item in hooks.aggregate(tmp_path)[0]]


def test_a_conforming_child_leaves_no_problem(tmp_path, monkeypatch):
    assert run_child(tmp_path, monkeypatch, "cli.main()") == []


def test_extra_stdout_from_a_child_is_detected(tmp_path, monkeypatch):
    problems = run_child(tmp_path, monkeypatch, "cli.main(standalone_mode=False); print('extra')")
    assert "child: the stdout received is not the rendered response" in problems


@pytest.mark.parametrize("flag", ["-I", "-S"])
def test_a_child_without_the_hook_is_detected(tmp_path, monkeypatch, flag):
    problems = run_child(tmp_path, monkeypatch, "cli.main()", flag)
    assert any("0 start records" in item for item in problems)


def test_a_child_whose_stdout_is_not_captured_is_detected(tmp_path, monkeypatch):
    problems = run_child(tmp_path, monkeypatch, "cli.main()", stdout=subprocess.DEVNULL)
    assert problems == ["child: its stdout was not captured, so its response cannot be checked"]


def test_an_explicit_environment_is_kept_and_extended(tmp_path, monkeypatch):
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.pathsep.join(sys.path)}
    assert run_child(tmp_path, monkeypatch, "cli.main()", env=env) == []


class ContractGroup:  # named like the adapters' root class, which is all the runner check looks at
    pass


@pytest.mark.parametrize(
    ("args", "stdout", "exit_code", "rendered", "standalone", "problem"),
    [
        (["x", "--json"], b"s", 0, [], True, "rendered no response"),
        (["x"], b"human", 0, [], True, None),
        (["x", "--json"], b"t\n", 0, [("a", 0), (hooks._stdout_sha256("t"), 0)], True, None),
        (["x", "--json"], b"a\n", 0, [(hooks._stdout_sha256("a"), 0), ("b", 0)], True, "not exactly"),
        (["x", "--json"], b"t\n", 1, [(hooks._stdout_sha256("t"), 2)], True, "exit code"),
        (["x", "--json"], b"t\n", 0, [(hooks._stdout_sha256("t"), 2)], False, None),
    ],
)
def test_an_in_process_invocation_ends_with_the_response_it_rendered_last(
    args, stdout, exit_code, rendered, standalone, problem
):
    problems = hooks.runner_problems(ContractGroup(), args, stdout, exit_code, rendered, standalone)
    assert problems == [] if problem is None else any(problem in item for item in problems), problems
    assert hooks.runner_problems(object(), args, stdout, exit_code, rendered, standalone) == []


def test_a_runner_problem_names_the_response_it_concerns(tmp_path):
    write(tmp_path, {"kind": "response", "id": None, "where": "process", "pid": 7, "render": 4, "command": "version",
                     "disposition": "producer", "test": "t::a", "exempt": [], "problems": [], "status": "ok",
                     "transport": "full", "tool": "ai4ts-cli", "stdout_sha256": "a" * 64, "code": 0},
          {"kind": "runner", "pid": 7, "render": 4, "test": "t::a", "exempt": [], "problem": "transport: bad"})  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert [(item["command"], item["problem"]) for item in problems] == [("version", "transport: bad")]
    assert producers == []


# These snippets are parser data, not imports executed by the tests.
@pytest.mark.parametrize(
    ("source", "expected"), json.loads(Path(__file__).with_name("tsa_cli_launcher_vectors.json").read_bytes())
)
def test_python_launcher_uses_import_syntax_not_text(source, expected):
    call = hooks._invocation([sys.executable, "-c", source, "version", "--json"])
    assert (None if call is None else call[0]) == expected


def test_invalid_and_unknown_capture_records_are_errors(tmp_path):
    write(tmp_path, {"kind": "other", "problem": "lost otherwise"}, {"kind": "started"})
    with (tmp_path / "1.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("not JSON\n")
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    for issue in ("unknown record kind", "malformed started", "invalid capture JSON"):
        assert any(issue in item["problem"] for item in problems)


def test_expected_cli_must_exit_after_start_and_capture_stdout(tmp_path):
    expected, started, _, _ = child_records("unfinished")
    write(tmp_path, expected, started)
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert len(problems) == 2 and all("0 " in item["problem"] for item in problems)


def test_waiver_must_match_the_typed_command_not_option_values(tmp_path):
    expected, started, _, _ = child_records("wrong-waiver", exempt=["data plan"])
    expected["argv"] = ["ai4ts-cli", "version", "--json", "data", "plan"]
    write(tmp_path, {"kind": "exemption", "test": "t::a", "commands": ["data plan"]}, expected, started)
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert len(problems) == 3
    assert any("0 response records" in item["problem"] for item in problems)


def test_a_waiver_for_each_command_must_be_used(tmp_path):
    write(tmp_path, {"kind": "exemption", "test": "t::a", "commands": ["data plan", "version"]},
          *child_records("a", stdout="c" * 64, exempt=["data plan", "version"]))  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert [(item["command"], item["problem"]) for item in problems] == [
        ("version", "an exemption that excuses nothing")
    ]


@pytest.mark.parametrize("unexpected_crlf", [False, True])
def test_binary_relay_observes_crlf_before_decoding(tmp_path, monkeypatch, unexpected_crlf):
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    args, _ = _child_command()
    script = f"from {OWN[1]} import cli; "
    if unexpected_crlf:
        script += (
            "import os, sys, tempfile; saved = os.dup(1); raw = tempfile.TemporaryFile(); "
            "os.dup2(raw.fileno(), 1); cli.main(standalone_mode=False); sys.stdout.flush(); "
            "os.dup2(saved, 1); raw.seek(0); os.write(1, raw.read().replace(b'\\n', b'\\r\\n')); "
        )
    else:
        script += "cli.main()"
    result = subprocess.run(
        [sys.executable, "-c", script, "--json", *args],
        capture_output=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
    )
    assert result.stdout.endswith(b"\r\n" if unexpected_crlf else b"\n")
    problems, producers = hooks.aggregate(tmp_path)
    assert (len(problems), len(producers)) == ((1, 0) if unexpected_crlf else (0, 1))


def test_a_text_mode_relay_cannot_attest_the_original_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    args, _ = _child_command()
    result = subprocess.run(
        [sys.executable, "-c", f"from {OWN[1]} import cli; cli.main()", "--json", *args],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
    )
    assert isinstance(result.stdout, str)
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert any("decoded stdout" in item["problem"] for item in problems)


def test_default_controller_turns_a_green_suite_red(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class Plugins:
        def get_plugin(self, name):
            return None

    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.delenv("TSA_CONFORMANCE_STRICT", raising=False)
    monkeypatch.delenv("TSA_CONFORMANCE_RELEASE", raising=False)
    write(tmp_path, {"kind": "other"})
    session = SimpleNamespace(config=SimpleNamespace(pluginmanager=Plugins()), exitstatus=0)
    hooks.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1
    summary = json.loads((tmp_path / "summary.json").read_bytes())
    assert summary["mode"] == "strict" and summary["pytest_exit"] == 1


def test_release_cannot_be_downgraded(monkeypatch):
    monkeypatch.setenv("TSA_CONFORMANCE_STRICT", "0")
    monkeypatch.setenv("TSA_CONFORMANCE_RELEASE", "1")
    with pytest.raises(pytest.UsageError, match="release"):
        hooks.pytest_configure(None)


def test_release_rejects_inactive_production_response(monkeypatch):
    monkeypatch.setenv("TSA_CONFORMANCE_RELEASE", "1")
    document = finished({}, payloads=None, command="inactive")
    assert any(
        "inactive command" in p for p in hooks.payload_problems(CORE, REGISTRY, document, "producer", production=True)
    )


def test_compaction_uses_top_level_flag(monkeypatch):
    records = []
    monkeypatch.setattr(hooks, "_write", records.append)
    document = CORE.build("t", "x", data={"nested": {"complete": False}}, payloads=1)
    CORE.render(document)
    assert records[-1]["transport"] == "full"


def test_required_capture_fields_cannot_match_as_null(tmp_path):
    expected, started, response, sent = child_records("misleading")
    response.pop("stdout_sha256")
    response.pop("code")
    sent.update(stdout_sha256=None, code=None)
    write(tmp_path, expected, started, response, sent)
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert sum("malformed" in p["problem"] for p in problems) == 2


def test_journal_uses_physical_lines_not_unicode_separators(tmp_path):
    expected, started, response, sent = child_records("unicode")
    response["notes_lint"] = ["a\u2028b"]
    (tmp_path / "1.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in (expected, started, response, sent)),
        encoding="utf-8",
    )
    problems, producers = hooks.aggregate(tmp_path)
    assert not problems and len(producers) == 1


def test_a_real_leaf_missing_its_declaration_is_rejected_at_finish(tmp_path, monkeypatch):
    _, command = _child_command()
    tool = hooks.TOOLS[OWN[0]]
    trusted = Path(CORE.__file__).with_name("payloads.json")
    registry = json.loads(trusted.read_bytes())  # isolating the negative must not mutate the adapter's cached dict
    expected = CORE.payload_generation(registry, command)
    assert expected is not None
    del registry["commands"][command]
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.setenv(hooks.RELEASE, "1")
    document = CORE.finish(tool, command, registry, data={})
    CORE.render(document)
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert any(p["command"] == command and "inactive command" in p["problem"] for p in problems)
    assert CORE.payload_generation(CORE.load_registry(trusted), command) == expected


def test_release_checks_a_child_that_names_an_undeclared_command(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("tsa_cli_core_child_copy", CORE.__file__)
    child_core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(child_core)
    hooks.wrap(child_core, "child")
    tool = hooks.TOOLS[OWN[0]]
    args, command = _child_command()
    registry = child_core.load_registry(Path(CORE.__file__).with_name("payloads.json"))
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.setenv(hooks.RELEASE, "1")
    monkeypatch.setattr(hooks, "CHILD_ID", "undeclared")
    text, code = child_core.render(child_core.finish(tool, "not a real command", registry, data={}))
    write(
        tmp_path,
        {"kind": "expected", "id": "undeclared", "argv": [tool, *args, "--json"], "test": "t::a", "exempt": []},
        {"kind": "started", "id": "undeclared"},
        {"kind": "transport", "id": "undeclared", "captured": True, "stdout_sha256": hooks._stdout_sha256(text),
         "code": code},
    )  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert not producers
    assert f"child: the response names not a real command; the argv runs {command}" in [p["problem"] for p in problems]


def test_release_does_not_treat_an_injected_test_leaf_as_production(tmp_path, monkeypatch):
    tool = hooks.TOOLS[OWN[0]]
    module, name = hooks.ROOTS[tool]
    root = getattr(import_module(module), name)

    @click.command("fixture-leaf")
    def temporary_test_leaf():
        pass

    monkeypatch.setitem(root.commands, temporary_test_leaf.name, temporary_test_leaf)
    registry = CORE.load_registry(Path(CORE.__file__).with_name("payloads.json"))
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.setenv(hooks.RELEASE, "1")
    CORE.render(CORE.finish(tool, temporary_test_leaf.name, registry, data={}))
    assert hooks.aggregate(tmp_path)[0] == []
