"""PyPOTS validation of model references in AI4TS plans."""

import json

import h5py
import pytest
from ai4ts.cli import cli as ai4ts_cli
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli as pypots_cli
from pypots.model_profiles import check_model_context, model_profile_reference


def test_new_profile_context_cannot_claim_other_current_bytes():
    ref = model_profile_reference("classification", "GRUD")
    check_model_context({"context": {"model_profile": ref}})
    with pytest.raises(ValueError, match="task"):
        check_model_context({"context": {"task": "imputation", "model_profile": ref}})
    ref["profile_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="profile"):
        check_model_context({"context": {"model_profile": ref}})


@pytest.mark.parametrize("changed_model_digest", [False, True])
def test_prepare_consumes_ai4ts_time_plan_and_checks_model_reference(tmp_path, changed_model_digest):
    source = tmp_path / "source.csv"
    source.write_text(
        "time,x\n" + "".join(f"2024-01-01T00:{row + (2 if row >= 5 else 0):02d}:00Z,{row}\n" for row in range(24))
    )
    reference = model_profile_reference("imputation", "SAITS")
    if changed_model_digest:
        reference["profile_sha256"] = "0" * 64
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "kind": "observation_index",
                "reason": "Use record steps on the irregular clock",
                "impact_acknowledged": True,
                "context": {"task": "imputation", "model_profile": reference},
            }
        )
    )
    plan_dir = tmp_path / "plan"
    runner = CliRunner()
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "plan",
            "--input",
            str(source),
            "--output",
            str(plan_dir),
            "--task",
            "imputation",
            "--timestamp",
            "time",
            "--features",
            "x",
            "--split_policy",
            "chronological",
            "--window_size",
            "2",
            "--time-selection",
            str(selection),
        ],
    )
    assert result.exit_code == 0, result.output
    plan_path = plan_dir / "plan.json"
    plan = json.loads(plan_path.read_text())
    assert plan["version"] == 2
    assert plan["time_selection"]["context"]["model_profile"] == reference
    output = tmp_path / "train.h5"
    result = runner.invoke(
        pypots_cli,
        [
            "data",
            "prepare",
            "--input",
            str(source),
            "--plan",
            str(plan_path),
            "--set_type",
            "train",
            "--output",
            str(output),
        ],
    )
    if changed_model_digest:
        assert result.exit_code != 0 and "profile reference" in str(result.exception)
        assert not output.exists()
    else:
        assert result.exit_code == 0, result.output
        with h5py.File(output) as data:
            assert data.attrs["ingestion_plan_sha256"] == plan["sha256"]
            assert list(data["X"].shape) == plan["preview"]["train"]["X_shape"]
