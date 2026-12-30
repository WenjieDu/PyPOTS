import json
from pathlib import Path

import h5py
from ai4ts.cli.data_cmd import data as ai4ts_data
from click.testing import CliRunner

from pypots.cli.data import data


def test_plan_prepare_and_clarification_do_not_train(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_text(
        "device_id,temperature,note\n" + "".join(f"{sid},{i % 7},keep\n" for sid in ("001", "NA") for i in range(51))
    )
    runner = CliRunner()
    pending = tmp_path / "pending"
    response = runner.invoke(
        ai4ts_data,
        ["plan", "--input", str(source), "--output", str(pending), "--task", "imputation"],
        catch_exceptions=False,
    )
    assert (
        response.exit_code == 0 and json.loads((pending / "plan.json").read_text())["status"] == "needs_clarification"
    )
    ready = tmp_path / "ready"
    response = runner.invoke(
        ai4ts_data,
        [
            "plan",
            "--input",
            str(source),
            "--output",
            str(ready),
            "--task",
            "imputation",
            "--sample-id",
            "device_id",
            "--features",
            "temperature",
            "--split-policy",
            "entity_chronological",
            "--rows-are-time",
            "--window-size",
            "3",
        ],
        catch_exceptions=False,
    )
    assert response.exit_code == 0, response.output
    plan = json.loads((ready / "plan.json").read_text())
    assert plan["status"] == "ready", plan
    # A valid plan is never refused for its size: real indented plans can exceed the generic declaration cap.
    monkeypatch.setattr("ai4ts.data_protocols.temporal.sources.MAX_DECLARATION_BYTES", 64)
    output = tmp_path / "train.h5"
    response = runner.invoke(
        data,
        [
            "prepare",
            "--input",
            str(source),
            "--output",
            str(output),
            "--plan",
            str(ready / "plan.json"),
            "--set_type",
            "train",
        ],
        catch_exceptions=False,
    )
    assert response.exit_code == 0, response.output
    with h5py.File(output) as file:
        assert list(file["X"].shape) == plan["preview"]["train"]["X_shape"]
        assert file.attrs["ingestion_plan_sha256"] == plan["sha256"]
    source.write_text(source.read_text().replace("keep", "changed", 1))
    response = runner.invoke(
        data,
        ["prepare", "--input", str(source), "--output", str(tmp_path / "bad.h5"), "--plan", str(ready / "plan.json")],
    )
    assert response.exit_code != 0 and not (tmp_path / "bad.h5").exists()


def test_old_ai4ts_plan_is_explicit_error(tmp_path, monkeypatch):
    import builtins

    original = builtins.__import__

    def legacy(name, *args, **kwargs):
        # AI4TS moved ingestion plans to a subpackage; the plan command imports the new path.
        if name == "ai4ts.data_protocols.preparation.ingestion_plans":
            raise ImportError("old AI4TS")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", legacy)
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n")
    response = CliRunner().invoke(
        ai4ts_data, ["plan", "--input", str(source), "--output", str(tmp_path / "plan"), "--task", "imputation"]
    )
    assert response.exit_code != 0 and "matching packages" in response.output


def test_unreadable_plan_is_a_plan_kind_refusal(tmp_path):
    import ai4ts.refusals
    from ai4ts.tsa_cli_core import load_registry

    from pypots.cli.pypots_cli import cli
    from tests.cli.test_tsa_cli_reasons import assert_produced

    source = tmp_path / "source.csv"
    source.write_text("a\n1\n2\n")
    registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    for content in ("null", "[]", "{", '{"version": 1, "request": {}, "x": NaN}'):
        plan = tmp_path / "plan.json"
        plan.write_text(content)
        output = tmp_path / "out.h5"
        args = ["data", "prepare", "--input", str(source), "--output", str(output), "--plan", str(plan)]
        for mode in ([], ["--json"]):
            reply = CliRunner().invoke(cli, [*args, "--set_type", "train", *mode])
            assert reply.exit_code == 1, (content, reply.output, reply.exception)
            assert not output.exists()
            if mode:
                details = {"expected_kind": "ingestion"}
                response = json.loads(reply.stdout)
                assert_produced(response, registry, "PLAN_KIND_MISMATCH", "matching", details=details, wrapped=True)
