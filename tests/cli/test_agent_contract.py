"""Exercise the machine-readable contract at the Click entry point."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from jsonschema import Draft202012Validator

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "tsa-cli-1.schema.json"
VALIDATOR = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def command_leaves(group, prefix=()):
    with click.Context(group) as context:
        for name in group.list_commands(context):
            command = group.get_command(context, name)
            path = (*prefix, name)
            if isinstance(command, click.Group):
                yield from command_leaves(command, path)
            else:
                yield pytest.param(path, command, id=" ".join(path))


def assert_response(result, path, status, exit_code):
    assert result.exit_code == exit_code, result.output
    VALIDATOR.validate(json.loads(result.stdout))
    response = load_child(result.stdout)
    VALIDATOR.validate(response)
    assert (response["tool"], response["command"], response["status"]) == ("pypots-cli", " ".join(path), status)
    return response


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE", "TIMESERIES_AI_HOME", "PYPOTS_HOME"):
        monkeypatch.setenv(name, str(tmp_path))


def required_args(command, tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    args = []
    for param in command.params:
        if not param.required:
            continue
        if isinstance(param.type, click.Choice):
            value = str(param.type.choices[0])
        elif isinstance(param.type, click.Path):
            value = str(source if param.type.file_okay else tmp_path)
        elif isinstance(param.type, (click.types.IntParamType, click.types.FloatParamType)):
            value = str(max(1, getattr(param.type, "min", 1) or 1))
        else:
            value = "example"
        if isinstance(param, click.Option):
            args.append(param.opts[0])
            if param.is_flag:
                continue
        args.extend([value] * max(1, param.nargs))
    return args


@pytest.mark.parametrize(("path", "command"), list(command_leaves(cli)))
def test_usage_error(path, command):
    result = CliRunner().invoke(cli, [*path, "--json", "--unknown-option"])
    response = assert_response(result, path, "error", 2)
    assert response["diagnostics"][0]["category"] == "USAGE"
    assert "--unknown-option" in response["diagnostics"][0]["message"]


@pytest.mark.parametrize(("path", "command"), list(command_leaves(cli)))
def test_input_error(path, command, tmp_path, monkeypatch):
    # Fail at the operation boundary so even service and write commands stay offline.
    def invalid_input(**params):
        print("operation detail")
        raise ValueError("Invalid fixture input.")

    monkeypatch.setenv("TSA_MATRIX_CASE", "!callback-replaced")
    monkeypatch.setattr(command, "callback", invalid_input)
    result = CliRunner().invoke(cli, [*path, *required_args(command, tmp_path), "--json"])
    response = assert_response(result, path, "error", 1)
    assert response["diagnostics"][0]["category"] == "INPUT"
    assert "operation detail" in result.stderr


def test_empty_run_has_structured_failure(tmp_path):
    path = ("backtest", "show")
    result = CliRunner().invoke(cli, [*path, "--run", str(tmp_path), "--json"])
    response = assert_response(result, path, "error", 1)
    refusal = response["diagnostics"][0]
    assert refusal["category"] == "STATE"
    assert refusal["cause"]["origin"] == "ai4ts-cli"
    assert refusal["cause"]["reason"] == "RUN_MANIFEST_MISSING"
    assert refusal["cause"]["fix"] and refusal["cause"]["requires_approval"] is True


def test_models_list_success():
    path = ("model", "list")
    response = assert_response(CliRunner().invoke(cli, [*path, "--json"]), path, "ok", 0)
    assert response["data"]["models"]


@pytest.mark.parametrize(
    ("path", "field"),
    [
        (("block", "list"), "blocks"),
        (("compose", "schema"), "schema_json"),
    ],
)
def test_catalogue_group_success(path, field):
    response = assert_response(CliRunner().invoke(cli, [*path, "--json"]), path, "ok", 0)
    assert response["data"][field]


def test_data_group_success(tmp_path):
    import h5py
    import numpy as np

    source = tmp_path / "samples.h5"
    with h5py.File(source, "w") as stream:
        stream["X"] = np.ones((2, 3, 1))
    path = ("data", "describe")
    result = CliRunner().invoke(cli, [*path, "--input", str(source), "--json"])
    assert assert_response(result, path, "ok", 0)["data"]["n_samples"] == 2


def test_verifier_success_without_a_receipt_cannot_supply_stage(tmp_path, monkeypatch):
    from ai4ts.evaluation import anomaly, samples

    from pypots.forecasting.backtest import verification as forecast
    from pypots.imputation.backtest import verification as imputation

    def verify(*args, **kwargs):
        return {"status": "verified", "test": False, "artifacts": 1}

    for module in (forecast, imputation, anomaly, samples):
        monkeypatch.setattr(module, "verify_run", verify)
    for group in ((), ("imputation",), ("anomaly",), ("classification",), ("clustering",)):
        path = ("backtest", *group, "verify")
        result = CliRunner().invoke(cli, [*path, "--run", str(tmp_path), "--json"])
        assert "stage" not in assert_response(result, path, "error", 1)["data"]


def test_unbound_view_cannot_supply_stage(tmp_path, monkeypatch):
    from importlib import import_module

    show = import_module("pypots.cli.backtest.show")
    monkeypatch.setattr(show, "show_run", lambda *_: {"status": "not_tested"})
    path = ("backtest", "show")
    result = CliRunner().invoke(cli, [*path, "--run", str(tmp_path), "--section", "test", "--json"])
    response = assert_response(result, path, "error", 1)
    assert "stage" not in response["data"] and not response["next_steps"]


def test_command_uses_registered_name_with_module_launcher():
    path = ("block", "list")
    result = CliRunner().invoke(cli, [*path, "--json"], prog_name="python -m pypots.cli.pypots_cli")
    assert_response(result, path, "ok", 0)


@pytest.mark.parametrize(
    "fault,reason,code",
    [
        ("occupied", "DETAIL_OUTPUT_OCCUPIED", 1),
        ("inside", "DETAIL_OUTPUT_INVALID", 2),
    ],
)
def test_detail_destination_refusal(tmp_path, monkeypatch, fault, reason, code):
    from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced

    source = tmp_path / "source.csv"
    source.write_text("x\n1\n")
    output = tmp_path / "output"

    if fault == "occupied":
        detail = tmp_path / "detail.json"
        detail.write_text("original")
        args = ["data", "convert", "--input", str(source), "--output", str(output)]
    else:
        detail = output / "detail.json"
        args = ["data", "convert", "--input", str(source), "--output", str(output)]
    result = CliRunner().invoke(cli, [*args, "--detail-output", str(detail)])
    assert result.exit_code == code, (result.output, result.exception)
    response = json.loads(result.stdout)
    assert_produced(response, REGISTRY, reason, "fresh")
    if fault == "occupied":
        assert detail.read_text() == "original"
    assert not output.exists()


@pytest.mark.parametrize("group", [(), ("imputation",), ("anomaly",), ("classification",), ("clustering",)])
@pytest.mark.parametrize("typed", [True, False])
def test_nonchecker_first_failure(tmp_path, monkeypatch, group, typed):
    from ai4ts.evaluation import anomaly, samples
    from ai4ts.refusals import refusal

    from pypots.forecasting.backtest import verification as forecast
    from pypots.imputation.backtest import verification as imputation

    def fail(*args, **kwargs):
        if typed:
            raise refusal(
                ValueError("legacy display"),
                "ANALYSIS_BINDING_MISMATCH",
                variant="restore",
                details={"check": "shape"},
                message="Verified record shape differs.",
            )
        raise ValueError("Unexpected verifier failure.")

    for module in (forecast, imputation, anomaly, samples):
        monkeypatch.setattr(module, "verify_run", fail)
    args = ["backtest", *group, "verify", "--run", str(tmp_path)]
    human = CliRunner().invoke(cli, args)
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert human.exit_code == machine.exit_code == 1
    value = json.loads(machine.stdout)
    assert len(value["diagnostics"]) == 1 and value["data"]["checks"][0]["check"] == "backtest"
    diagnostic = value["diagnostics"][0]
    if typed:
        assert diagnostic["category"] == "STATE"
        assert diagnostic["message"] == diagnostic["cause"]["message"] == "Verified record shape differs."
        assert diagnostic["cause"]["reason"] == "ANALYSIS_BINDING_MISMATCH"
        assert diagnostic["cause"]["requires_approval"] is True
    else:
        assert diagnostic["category"] == "INTERNAL"
        assert diagnostic["message"] == "Unexpected verifier failure."
        assert not {"reason", "fix", "fix_commands"} & diagnostic.keys()


def _activate(tmp_path, monkeypatch, *commands):
    """Activate COMMANDS through a fixture registry (round 8 review F4)."""
    from pypots.cli import agent_contract

    outcome = {"type": "object", "properties": {}}
    registry = {"origin": "pypots-cli", "generation": 1, "review_keys": {}, "commands": {
        command: {"outcomes": {"ok": outcome, "needs_input": outcome, "error": outcome}} for command in commands
    }}  # fmt: skip
    path = tmp_path / "payloads.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    monkeypatch.setattr(agent_contract, "PAYLOADS", path)


def test_controls_of_an_active_command_are_never_projected_or_marked(tmp_path, monkeypatch):
    _activate(tmp_path, monkeypatch, "backtest status")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "--help").mkdir()  # an existing directory named like the eager option, given as a value
    controls = (["backtest", "status", "--help", "--json"], ["backtest", "status", "--json"])
    for args in controls:
        response = json.loads(CliRunner().invoke(cli, args).stdout)
        assert "payloads" not in response, args
    for args in (
        ["backtest", "status", "--run", "--help", "--json"],
        ["backtest", "status", "--run", str(tmp_path), "--json"],
    ):
        response = json.loads(CliRunner().invoke(cli, args).stdout)
        assert response["payloads"] == 1, args  # the leaf ran: its result is projected and marked


def test_a_response_that_cannot_be_collected_or_encoded_is_the_fallback(capsys):
    from pypots.cli.agent_contract import Response, _finish

    for response in (Response(diagnostics=None), Response(data={"path": "x\udcff"}), Response(broken=True)):
        document = _finish(response)
        assert [item["reason"] for item in document["diagnostics"]] == ["RESPONSE_CONSTRUCTION_FAILED"]
        assert "payloads" not in document and document["data"] == {}
    explained = Response(diagnostics=[{"reason": "SOURCE_MISSING"}, {"reason": "x\nINJECTED"}, None], broken=True)
    _finish(explained)
    assert capsys.readouterr().err.splitlines()[-1:] == ["pypots-cli: SOURCE_MISSING"]


def test_a_command_that_forwards_or_invokes_another_keeps_its_identity(tmp_path, monkeypatch):
    """Contexts a leaf creates never change the parsed command (round 8 re-review R3)."""
    from pypots.cli import agent_contract

    _activate(tmp_path, monkeypatch, "forward", "invoke")

    @click.command("inner")
    @click.option("--value", type=int, default=1)
    def inner(value):
        return {"rows": value}

    @click.group(cls=agent_contract.ContractGroup)
    def root():
        pass

    @root.command("forward")
    @click.option("--value", type=int, default=3)
    @click.pass_context
    def forward(ctx, value):
        return ctx.forward(inner)

    @root.command("invoke")
    @click.pass_context
    def invoke(ctx):
        return ctx.invoke(inner, value=3)

    agent_contract.add_json_options(root)
    for command in ("forward", "invoke"):
        response = json.loads(CliRunner().invoke(root, [command, "--json"]).stdout)
        assert (response["command"], response.get("payloads"), response["status"]) == (command, 1, "ok"), response
        assert response["data"] == {"unstable": {"rows": 3}}, response
