"""The tsa-cli/1 conformance hooks themselves (round 8 §11); identical in AI4TS, PyPOTS and AgenticTSA."""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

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
    assert any(
        "stage only" in item or "disagrees" in item for item in hooks.transport_problems(CORE, document, widened, code)
    )
    assert hooks.transport_problems(CORE, document, text + "\nextra", code) == [
        "transport: stdout is not one JSON document"
    ]


def write(directory, *records):
    with (directory / "1.jsonl").open("a", encoding="utf-8") as stream:
        stream.writelines(json.dumps(record) + "\n" for record in records)


def child_records(correlation, *, stdout="s", code=0, test="t::a", exempt=()):
    return [
        {"kind": "expected", "id": correlation, "argv": ["ai4ts-cli", "data", "plan", "--json"], "test": test,
         "exempt": list(exempt)},
        {"kind": "started", "id": correlation},
        {"kind": "response", "id": correlation, "where": "child", "command": "data plan", "disposition": "producer",
         "stdout_sha256": "s", "code": 0, "test": test, "exempt": list(exempt), "problems": [], "tool": "ai4ts-cli",
         "status": "ok", "transport": "full"},
        {"kind": "transport", "id": correlation, "captured": True, "stdout_sha256": stdout, "code": code},
    ]  # fmt: skip


def test_children_are_matched_exactly(tmp_path):
    write(tmp_path, *child_records("a"))
    assert hooks.aggregate(tmp_path)[0] == []
    write(tmp_path, *child_records("b", stdout="other", code=2))
    write(tmp_path, *child_records("c")[:1], *child_records("d")[1:], child_records("e")[2])
    problems = [item["problem"] for item in hooks.aggregate(tmp_path)[0]]
    assert "child: the stdout received is not the rendered response" in problems
    assert "child: the exit code received is not the response's" in problems
    assert sum("0 start records" in item or "0 response records" in item for item in problems) == 2  # c
    assert {"child: a start record without a registration", "child: a response record without a registration",
            "child: a transport record without a registration"} <= set(problems)  # fmt: skip


def test_an_exemption_excuses_only_its_commands_and_must_be_used(tmp_path):
    write(tmp_path, {"kind": "exemption", "test": "t::a", "commands": ["data plan"]}, *child_records("a", stdout="x",
          exempt=["data plan"]), {"kind": "exemption", "test": "t::b", "commands": ["data plan"]})  # fmt: skip
    write(tmp_path, {"kind": "response", "id": None, "command": "version", "disposition": "producer", "test": "t::a",
                     "exempt": ["data plan"], "problems": ["transport: bad"]})  # fmt: skip
    problems, producers = hooks.aggregate(tmp_path)
    assert [(item["test"], item["problem"]) for item in problems] == [
        ("t::a", "transport: bad"),
        ("t::b", "an exemption that excuses nothing"),
    ]
    assert [record["command"] for record in producers] == ["version"]  # excused responses never count as coverage


def run_child(tmp_path, monkeypatch, code, *flags, env=None):
    monkeypatch.setenv("TSA_CONFORMANCE_DIR", str(tmp_path))
    monkeypatch.delenv(hooks.EXEMPT, raising=False)
    script = f"from {OWN[1]} import cli; {code}"
    env = env or {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, *flags, "-c", script, "version", "--json"], capture_output=True, check=False,
                   env=env, cwd=ROOT)  # fmt: skip
    return [item["problem"] for item in hooks.aggregate(tmp_path)[0]]


def test_a_conforming_child_leaves_no_problem(tmp_path, monkeypatch):
    assert run_child(tmp_path, monkeypatch, "cli.main()") == []


def test_extra_stdout_from_a_child_is_detected(tmp_path, monkeypatch):
    problems = run_child(tmp_path, monkeypatch, "cli.main(standalone_mode=False); print('extra')")
    assert "child: the stdout received is not the rendered response" in problems


def test_a_child_without_the_hook_is_detected(tmp_path, monkeypatch):
    problems = run_child(tmp_path, monkeypatch, "cli.main()", "-I")
    assert any("0 start records" in item for item in problems)


def test_an_explicit_environment_is_kept_and_extended(tmp_path, monkeypatch):
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.pathsep.join(sys.path)}
    assert run_child(tmp_path, monkeypatch, "cli.main()", env=env) == []
