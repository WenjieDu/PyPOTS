"""Validate typed continuation vectors at the machine response boundary."""

import json

import click
import pytest
from click.testing import CliRunner

from pypots.cli.agent_contract import CommandError, ContractGroup, _active, add_json_options, publish
from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core


@pytest.mark.parametrize(
    "args",
    [
        ["backtest", "absent", "--run", "study", "--json"],
        ["backtest", "status", "--run", "study", "--json", "--not-registered"],
        ["backtest", "status", "--json", "--run"],
        ["backtest", "status", "--json"],
        ["backtest", "status", "--json", "--run", "-ambiguous"],
        ["backtest", "status", "--run", "study", "--run", "study", "--json"],
        ["backtest", "show", "--run", "study", "--json", "--offset", "-1"],
        ["backtest", "show", "--run", "study", "--json", "--offset", "nan"],
        ["backtest", "show", "--run", "study", "--json", "--section", "not-a-section"],
        ["backtest", "select", "--json", "--input", "load.h5"],
        ["data", "reconstruct", "--json", "--predictions", "load.h5"],
        ["backtest", "status", "--json", "--run="],
        ["backtest", "--", "status", "--run", "study", "--json"],
        ["--", "info", "--json"],
        ["info", "--json", "--help"],
        ["--run", ".", "backtest", "status", "--run", "study", "--json"],
    ],
)
def test_invalid_local_argv(args):
    from pypots.cli.next_steps import validate_route

    with pytest.raises(ValueError):
        validate_route(cli, ["pypots-cli", *args], require_json=True)


def test_vector_boundaries_and_no_execution(monkeypatch):
    from pypots.cli.next_steps import validate_route

    def forbidden(*args, **kwargs):
        pytest.fail("Route validation must not invoke Click parsing, callbacks or conversions")

    leaf = cli.get_command(click.Context(cli), "backtest").commands["status"]
    monkeypatch.setattr(leaf, "parse_args", forbidden)
    monkeypatch.setattr(leaf, "make_context", forbidden)
    monkeypatch.setattr(leaf, "callback", forbidden)
    monkeypatch.setattr(click.Path, "convert", forbidden)
    monkeypatch.setattr(leaf.params[0], "callback", forbidden)
    validate_route(
        cli,
        ["pypots-cli", "backtest", "status", "--json", "--run=-quoted 'path'"],
        require_json=True,
    )


def test_multi_value_option_takes_separate_tokens():
    from pypots.cli.next_steps import validate_route

    @click.group()
    def root():
        pass

    @root.command()
    @click.option("--json", is_flag=True)
    @click.option("--pair", nargs=2)
    def leaf(json, pair):
        pass

    validate_route(root, ["pypots-cli", "leaf", "--pair", "a", "b", "--json"], require_json=True)
    with pytest.raises(ValueError):
        validate_route(root, ["pypots-cli", "leaf", "--pair=a", "b", "--json"], require_json=True)


def test_occupied_detail_does_not_get_reused(tmp_path):
    from pypots.cli.next_steps import validate_route

    output = tmp_path / "already used.json"
    output.write_text("Keep existing evidence.")
    with pytest.raises(ValueError):
        validate_route(cli, ["pypots-cli", "info", "--json", "--detail-output", str(output)], require_json=True)
    assert output.read_text() == "Keep existing evidence."


@pytest.mark.parametrize(
    ("case", "expected_status"),
    [
        ("ok", "ok"),
        ("error", "error"),
        ("question", "needs_input"),
        ("wrong leaf", "error"),
        ("nonbool", "error"),
        ("empty why", "error"),
        ("foreign", "error"),
        ("notes", "error"),
    ],
)
def test_settlement_and_producer_defect(case, expected_status, monkeypatch):
    from pypots.cli.next_steps import offer_step

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--json", is_flag=True)
    def destination(json):
        pytest.fail("A published route must never be executed by the producer")

    @tree.command()
    @click.option("--json", is_flag=True)
    def source(json):
        argv = ["pypots-cli", "destination", "--json"]
        if case == "wrong leaf":
            argv[1] = "nonexistent"
        if case == "foreign":
            argv[0] = "ai4ts-cli"
        offer_step(
            argv, requires_approval=0 if case == "nonbool" else False, why="" if case == "empty why" else "Read."
        )
        if case == "error":
            raise CommandError("No evidence.", category="STATE", fix="Provide evidence.", requires_approval=True)
        if case == "question":
            _active.get().questions.append(
                core.question("pypots-cli", "CHOICE_REQUIRED", "Which series?", "Select the target.")
            )
        publish({"notes": [{"text": "Try `pypots-cli destination --json`."}]} if case == "notes" else {})

    add_json_options(tree)
    monkeypatch.setenv("TSA_CONFORMANCE_STRICT", "1")
    result = CliRunner().invoke(tree, ["source", "--json"])
    response = json.loads(result.stdout)
    assert response["status"] == expected_status, response
    if case == "ok":
        assert response["next_steps"] == [
            core.step(["pypots-cli", "destination", "--json"], requires_approval=False, why="Read.")
        ]
    else:
        assert not response["next_steps"]
    if case == "error":
        assert response["diagnostics"][0]["fix"] == "Provide evidence."
        assert "fix_commands" not in response["diagnostics"][0]
    elif case not in {"ok", "question"}:
        assert response["diagnostics"][0]["reason"] == "RESPONSE_CONSTRUCTION_FAILED"


def test_legacy_display_hints_and_inner_callback_never_emit_outer_steps():
    from pypots.cli.next_steps import offer_step

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--json", is_flag=True)
    def inner(json):
        offer_step(["pypots-cli", "inner", "--json"], requires_approval=True, why="Inspect.")
        publish({"next_step": "pypots-cli inner --json", "next_steps": ["pip install imaginary"]})

    @tree.command()
    @click.option("--json", is_flag=True)
    @click.pass_context
    def outer(ctx, json):
        ctx.invoke(inner, json=json)

    add_json_options(tree)
    result = CliRunner().invoke(tree, ["outer", "--json"])
    response = core.load_child(result.stdout)
    assert (result.exit_code, response["command"], response["next_steps"], response["data"]) == (0, "outer", [], {})


@pytest.mark.parametrize("valid", [False, True])
def test_only_the_outer_typed_fix_can_be_used(valid):
    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--json", is_flag=True)
    def status(json):
        pytest.fail("The recovery must not run during response construction")

    @tree.command()
    @click.option("--json", is_flag=True)
    def blocked(json):
        raise CommandError(
            "Evidence is missing.",
            category="STATE",
            fix="Inspect the run.",
            requires_approval=True,
            fix_commands=[
                core.step(["pypots-cli", "status" if valid else "unregistered", "--json"], requires_approval=False)
            ],
        )

    add_json_options(tree)
    result = CliRunner().invoke(tree, ["blocked", "--json"])
    response = core.load_child(result.stdout)
    assert result.exit_code == 1 and response["next_steps"] == []
    diagnostic = response["diagnostics"][0]
    if valid:
        assert diagnostic["fix_commands"][0]["argv"] == ["pypots-cli", "status", "--json"]
    else:
        assert diagnostic["reason"] == "RESPONSE_CONSTRUCTION_FAILED"


@pytest.mark.parametrize(
    "text",
    [
        "Inspect `pypots-cli show load`.",
        "```bash\npypots-cli status load\n```",
        "$ command: `$ /bin/pypots-cli status`",
        "`'pypots-cli' validate`.",
        "`python3 -m pypots`.",
        "`pip install imaginary`",
    ],
)
def test_commands_in_notes_are_not_display_facts(text):
    from pypots.cli.next_steps import check_notes

    with pytest.raises(ValueError):
        check_notes({"unstable": {"notes": [{"text": text}]}})


@pytest.mark.parametrize("text", ["The tool is `pypots-cli`.", "Project `/tmp/pypots-cli`.", "Power column `load_kw`."])
def test_display_facts_are_still_allowed(text):
    from pypots.cli.next_steps import check_notes

    check_notes({"notes": [{"text": text}]})
    check_notes({"notes": "Architecture notes are scalar text."})


def test_a_cause_can_explain_but_never_supplies_outer_argv():
    from pypots.cli.agent_contract import report

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    def blocked():
        child = core.diagnostic(
            "ai4ts-cli",
            "STATE",
            "The originating result was unavailable.",
            fix="Inspect the original result.",
            fix_commands=[core.step(["ai4ts-cli", "data", "plan-summary", "--json"], requires_approval=False)],
        )
        later = core.diagnostic(
            "pypots-cli",
            "STATE",
            "An additional check did not complete.",
            fix="Check the related plan.",
            fix_commands=[core.step(["pypots-cli", "invented", "--json"], requires_approval=True)],
        )
        report([core.wrap("pypots-cli", child, "The child did not produce a result."), later])

    add_json_options(tree)
    result = CliRunner().invoke(tree, ["blocked", "--json"])
    response = core.load_child(result.stdout)
    assert result.exit_code == 1 and not response["next_steps"]
    outer, secondary = response["diagnostics"]
    assert "fix_commands" not in outer and "fix_commands" not in secondary
    assert outer["cause"]["fix_commands"][0]["argv"][0] == "ai4ts-cli"


def test_block_keeps_its_scalar_architecture_note():
    result = CliRunner().invoke(cli, ["block", "describe", "transformer_encoder", "--json"])
    response = core.load_child(result.stdout)
    assert result.exit_code == 0 and response["status"] == "ok", response
    assert isinstance(response["data"]["notes"], str) and response["data"]["notes"]
    assert not response["next_steps"]


def test_entity_page_discloses_fresh_csv_export(tmp_path):
    from pypots.cli.agent_contract import Response
    from pypots.cli.backtest.payloads import Backtest

    run = tmp_path / "sensor's load"
    backtest = Backtest("backtest show", {"output": run, "section": "entities"}, None)
    response = Response(data={"total": 12, "next_offset": 10, "rows": []})
    backtest._forecast(response, {}, {})
    ((argv, why, approval),) = response.next_steps
    assert argv == [
        "pypots-cli",
        "backtest",
        "show",
        "--run",
        str(run),
        "--section",
        "entities",
        "--offset",
        "10",
        "--json",
    ]
    assert "fresh temporary CSV" in why
    assert approval is False
