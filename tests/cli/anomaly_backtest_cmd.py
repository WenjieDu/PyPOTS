"""Threshold-free PyPOTS CLI scoring and held-out receipt checks."""

import json
from hashlib import sha256

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


@pytest.mark.parametrize("version", [1, 2])
def test_anomaly_cli(tmp_path, version):
    from ai4ts.evaluation.anomaly import build_plan

    def write(name, array):
        path = tmp_path / f"{name}.npy"
        np.save(path, array)
        return {"path": path.name, "rows": len(array), "sha256": sha256(path.read_bytes()).hexdigest()}

    source = tmp_path / "source.json"
    values = np.sin(np.arange(24)[:, None] / 3)
    val = values.copy()
    val[7] += 8
    truth = (np.arange(24) == 7).astype(int)
    files = {"train": write("train", values), "val": write("val", val), "test": write("test", val)}
    files.update(val_truth=write("val-truth", truth), test_truth=write("test-truth", truth))
    if version == 2:
        files["time_grid"] = {"cadence_seconds": 3600, "start": "2024-01-01T00:00:00Z"}
    source.write_text(json.dumps({"mode": "point", "entities": {"normalized": files}}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({**build_plan(source), "version": version}))
    output = tmp_path / "run"

    def call(verb, *args, ok=True):
        result = CliRunner().invoke(cli, ["backtest", "anomaly", verb, *map(str, args)])
        assert (result.exit_code == 0) == ok, result.output or repr(result.exception)
        return result

    result = call(
        "select",
        "--input",
        source,
        "--plan",
        plan,
        "--output_dir",
        output,
        "--max_epochs",
        1,
        "--window",
        8,
        "--json",
        *(("--bootstrap", 10, "--block", 1) if version == 2 else ()),
    )
    selected = load_child(result.stdout)["data"]
    assert selected["selected_method"] == "DLinear"
    val_row = selected["candidates"][0]
    assert (
        json.loads((output / "selection.json").read_text())["candidates"][0]["details"]["entity_configs"]["normalized"][
            "epochs"
        ]
        == 1
    )
    assert not (output / "test.json").exists()
    assert load_child(call("verify", "--run", output, "--json").stdout)["data"]["test_accesses"] == 0
    tested = load_child(call("test", "--run", output, "--json").stdout)["data"]
    assert tested["candidates"][0]["score"] == val_row["score"]
    assert tested["bootstrap"] == selected["bootstrap"]
    if version == 2:
        assert tested["bootstrap"]["block_count"] == 24
        assert tested["longest_test_event"] == 1
    else:
        assert tested["bootstrap"]["scheme"] is None and "comparisons" not in tested
    assert "--exploratory" in call("test", "--run", output, ok=False).output
    assert load_child(call("verify", "--run", output, "--json").stdout)["data"]["test_accesses"] == 1
    report = call("report", "--run", output).output
    assert "Point PR-AUC" in report and "Legacy event F1" in report
    for flags in ([], ["--json"]):
        bad = call("report", "--run", output, "--check", *flags, ok=False)
        assert bad.exit_code == 2 and "Provide --output" in bad.output
        if flags:
            assert json.loads(bad.stdout)["diagnostics"][0]["category"] == "USAGE"
    assert ("Composite F1" in report) == (version == 2)
    assert ("composite_f1" in val_row["score"]) == (version == 2)
    assert ("event_f1" in val_row["score"]) == (version == 1)
    assert load_child(call("show", "--run", output, "--json").stdout)["data"]["stage"] == "tested"
