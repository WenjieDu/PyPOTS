import json

import h5py
from ai4ts.cli.data_cmd import data as ai4ts_data
from click.testing import CliRunner

from pypots.cli.data import data


def test_plan_prepare_and_clarification_do_not_train(tmp_path):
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
            "--sample_id",
            "device_id",
            "--features",
            "temperature",
            "--split_policy",
            "entity_chronological",
            "--window_size",
            "3",
        ],
        catch_exceptions=False,
    )
    assert response.exit_code == 0, response.output
    plan = json.loads((ready / "plan.json").read_text())
    assert plan["status"] == "ready", plan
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
        if name in {"ai4ts.data_protocols.ingestion", "ai4ts.data_protocols.preparation.ingestion_plans"}:
            raise ImportError("old AI4TS")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", legacy)
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n")
    response = CliRunner().invoke(
        ai4ts_data, ["plan", "--input", str(source), "--output", str(tmp_path / "plan"), "--task", "imputation"]
    )
    assert response.exit_code != 0 and "matching packages" in response.output
