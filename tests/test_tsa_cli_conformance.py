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
        (["ai4ts-cli", "version"], False),
        (["ai4ts-cli", "run", "--", "--json"], False),
        (["git", "status"], False),
    ],
)
def test_cli_children_are_recognized_by_entry_point_and_machine_mode(argv, expected):
    assert hooks.cli_child(argv) is expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ("ai4ts-cli --detail-output data version", "version"),
        ("ai4ts-cli data --detail-output profile inspect x.csv --json", "data inspect"),
        ("ai4ts-cli --json --detail-output=data version", "version"),
        ("agentictsa --detail-output forecast doctor", "doctor"),
        ("pypots-cli --json tune", "tune"),
        ("pypots-cli model profile --json", "model profile"),
        ("ai4ts-cli --unknown version", "version"),
        ("ai4ts-cli -- version", "version"),
        ("ai4ts-cli --json -- version", "version"),
        ("ai4ts-cli data --json -- inspect x.csv", "data inspect"),
        ("pypots-cli --json -- model profile --task imputation", "model profile"),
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
                     "pypots": (["model", "profile", "--task", "imputation", "--name", "SAITS"], "model profile")}[OWN[0]]  # fmt: skip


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
    command = {"ai4ts": "version", "pypots": "model profile", "agentictsa": "doctor"}[OWN[0]]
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


def child_records(correlation, *, stdout="s", code=0, test="t::a", exempt=(), captured=True, command="data plan"):
    return [
        {"kind": "expected", "id": correlation, "argv": ["ai4ts-cli", "data", "plan", "--json"], "test": test,
         "exempt": list(exempt)},
        {"kind": "started", "id": correlation},
        {"kind": "response", "id": correlation, "where": "child", "command": command, "disposition": "producer",
         "stdout_sha256": "s", "code": 0, "test": test, "exempt": list(exempt), "problems": [], "tool": "ai4ts-cli",
         "status": "ok", "transport": "full"},
        {"kind": "transport", "id": correlation, "captured": captured, "stdout_sha256": stdout if captured else None,
         "code": code},
    ]  # fmt: skip


def test_children_are_matched_exactly(tmp_path):
    write(tmp_path, *child_records("a"))
    assert hooks.aggregate(tmp_path)[0] == []
    write(tmp_path, *child_records("b", stdout="other", code=2))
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
    write(tmp_path, {"kind": "exemption", "test": "t::a", "commands": ["data plan"]}, *child_records("a", stdout="x",
          exempt=["data plan"]), {"kind": "exemption", "test": "t::b", "commands": ["data plan"]})  # fmt: skip
    write(tmp_path, {"kind": "response", "id": None, "command": "version", "disposition": "producer", "test": "t::a",
                     "exempt": ["data plan"], "problems": ["transport: bad"]},
          {"kind": "response", "id": None, "command": "version", "disposition": "producer", "test": "t::a",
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
                     "disposition": "producer", "test": "t::a", "exempt": [], "problems": []},
          {"kind": "runner", "pid": 7, "render": 4, "test": "t::a", "exempt": [], "problem": "transport: bad"})  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert [(item["command"], item["problem"]) for item in problems] == [("version", "transport: bad")]
    assert producers == []
