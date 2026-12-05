"""Exercise the sample backtest CLI, including the held-out access ledger."""

import json

import numpy as np
from click.testing import CliRunner

from pypots.cli.backtest import backtest
from pypots.cli.pypots_cli import cli


def test_classification_representation_backtest(tmp_path, monkeypatch):
    from ai4ts.evaluation.receipts import read_json

    import pypots.sample_backtest.candidates as models

    monkeypatch.setattr(models, "find_spec", lambda _: None)
    source = tmp_path / "source.json"
    y = np.tile([0, 1], 12)
    x = np.random.default_rng(2024).normal(size=(24, 8, 1)) + y[:, None, None]
    np.save(tmp_path / "values.npy", x)
    source.write_text(
        json.dumps({"values": "values.npy", "labels": y.tolist(), "split": ["train"] * 20 + ["test"] * 4})
    )
    runner = CliRunner()

    def run(*args):
        result = runner.invoke(cli, ["backtest", "classification", *map(str, args), "--json"])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)["data"]

    plan, output = tmp_path / "plan.json", tmp_path / "run"
    run("plan", "--input", source, "--output", plan)
    selection = run(
        "select",
        "--input",
        source,
        "--plan",
        plan,
        "--output_dir",
        output,
        "--candidates",
        "TS2Vec-LR,Raindrop",
        "--max_epochs",
        1,
        "--independent-samples",
        "--bootstrap",
        12,
    )
    assert selection["selected_method"] == "TS2Vec-LR"
    assert selection["candidates"][1]["status"] == "ineligible"
    assert read_json(output / "manifest.json")["test_access"] == []
    test = run("test", "--run", output)
    assert test["sample_count"] == 4
    assert test["bootstrap"] == selection["bootstrap"] == read_json(output / "run.json")["bootstrap"]
    assert test["bootstrap"]["scheme"] == "independent_sample_bootstrap"
    assert test["bootstrap"]["independent_samples"] is True and test["bootstrap"]["replicates"] == 12
    assert run("verify", "--run", output)["test_accesses"] == 1
    repeat = runner.invoke(backtest, ["classification", "test", "--run", str(output)])
    assert "--exploratory" in repeat.output
