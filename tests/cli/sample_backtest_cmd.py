"""Exercise the sample backtest CLI, including the held-out access ledger."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.backtest import backtest
from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


@pytest.mark.parametrize("provenance", [False, True])
def test_classification_representation_backtest(tmp_path, monkeypatch, provenance):
    from ai4ts.evaluation.receipts import read_json

    import pypots.sample_backtest.candidates as models

    monkeypatch.setattr(models, "find_spec", lambda _: None)
    source = tmp_path / "source.json"
    count = 200 if provenance else 24
    y = np.tile([0, 1], count // 2)
    x = np.random.default_rng(2024).normal(size=(count, 8, 1)) + y[:, None, None]
    np.save(tmp_path / "values.npy", x)
    metadata = {"values": "values.npy", "labels": y.tolist()}
    if provenance:
        metadata.update(timelines=["series"] * count, starts=list(range(count)))
    else:
        metadata["split"] = ["train"] * 20 + ["test"] * 4
    source.write_text(json.dumps(metadata))
    runner = CliRunner()

    def run(*args, ok=True):
        result = runner.invoke(cli, ["backtest", "classification", *map(str, args), "--json"])
        assert (result.exit_code == 0) == ok, result.output
        envelope = load_child(result.stdout)
        return envelope["data"] if ok else envelope["diagnostics"][0]

    plan, output = tmp_path / "plan.json", tmp_path / "run"
    run("plan", "--input", source, "--output", plan)
    options = (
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
        "--bootstrap",
        12,
    )
    diagnostic = run(*options, "--block", 8, ok=False)
    assert diagnostic["category"] == "INPUT"
    cause = diagnostic["cause"]
    assert cause["origin"] == "ai4ts-cli" and cause["requires_approval"] is True
    if provenance:
        assert cause["reason"] == "BOOTSTRAP_SUPPORT_TOO_SHORT"
        assert cause["details"] == {"complete_blocks": 5, "minimum": 20, "block": 8}
        assert "5 complete blocks" in cause["message"] and "shorter block" in cause["fix"]
    else:
        assert cause["reason"] == "BOOTSTRAP_BLOCK_INVALID"
        assert cause["details"] == {"check": "unit", "unit": "entity_or_sample", "minimum": 1}
        assert "Use --block 1." in cause["message"]
    bootstrap_options = ("--block", 2) if provenance else ("--independent-samples",)
    selection = run(*options, *bootstrap_options, "--output_dir", tmp_path / "selected")
    output = tmp_path / "selected"
    assert selection["selected_method"] == "TS2Vec-LR"
    assert selection["candidates"][1]["status"] == "ineligible"
    assert read_json(output / "manifest.json")["test_access"] == []
    test = run("test", "--run", output)
    assert test["n_samples"] == (40 if provenance else 4)
    assert test["bootstrap"] == selection["bootstrap"]
    assert test["bootstrap"].items() <= read_json(output / "run.json")["bootstrap"].items()
    assert test["bootstrap"]["replicates"] == 12
    if provenance:
        assert test["bootstrap"]["scheme"] == "shared_time_blocks"
        assert test["bootstrap"]["block_count"] == 20
        report = run("report", "--run", output)["report"]
        assert "The split places the windows on no common clock." in report
        assert "\n\nSample starts share a position axis." in report
        assert "remains valid for unrelated timelines" in report
    else:
        assert test["bootstrap"]["scheme"] is None and test["bootstrap"]["independent_samples"] is True
        assert "The test has 4 samples. An interval needs at least 20." in run("report", "--run", output)["report"]
    assert run("verify", "--run", output)["test_accesses"] == 1
    before = (output / "manifest.json").read_bytes()
    for mode in ([], ["--json"]):
        wrong = runner.invoke(cli, ["backtest", "clustering", "verify", "--run", str(output), *mode])
        assert wrong.exit_code == 1 and "Expected a clustering run" in wrong.output
        if mode:
            diagnostic = json.loads(wrong.stdout)["diagnostics"][0]
            assert diagnostic["category"] == "INPUT" and diagnostic["cause"]["origin"] == "ai4ts-cli"
            assert diagnostic["cause"]["reason"] == "PLAN_KIND_MISMATCH"
    assert (output / "manifest.json").read_bytes() == before
    repeat = runner.invoke(backtest, ["classification", "test", "--run", str(output)])
    assert "--exploratory" in repeat.output


def test_sample_plan_passes_the_embargo_through(tmp_path):
    source = tmp_path / "source.json"
    np.save(tmp_path / "values.npy", np.zeros((60, 4, 1)))
    labels = np.tile([0, 1], 30).tolist()
    source.write_text(
        json.dumps({"values": "values.npy", "labels": labels, "timelines": ["line"] * 60, "starts": list(range(60))})
    )
    runner = CliRunner()

    def plan(*extra):
        args = ["backtest", "classification", "plan", "--input", str(source), "--output", str(tmp_path / "plan.json")]
        return runner.invoke(cli, [*args, *extra, "--json"])

    assert plan("--embargo", "6").exit_code == 0
    assert json.loads((tmp_path / "plan.json").read_text())["embargo"] == 6
    refused = plan("--embargo", "2")
    assert refused.exit_code == 1 and "one window length" in json.loads(refused.stdout)["diagnostics"][0]["message"]


@pytest.mark.parametrize("overlap", [False, True])
def test_the_report_names_timelines_learned_from_while_another_is_tested(tmp_path, overlap):
    count, starts = 80, [4 * i for i in range(80)]
    y = np.tile([0, 1], count)
    np.save(tmp_path / "values.npy", np.random.default_rng(0).normal(size=(2 * count, 4, 1)) + y[:, None, None])
    hours = [start + 4 * 40 * shift for shift in (0, 1) for start in starts]
    first = np.datetime64("2031-03-01T00:00:00")
    source = {
        "values": "values.npy",
        "labels": y.tolist(),
        "timelines": ["first"] * count + ["second"] * count,
        "starts": starts * 2,
        "start_times": [f"{first + np.timedelta64(hour, 'h')}Z" for hour in hours],
    }
    if overlap:
        source["split"] = (["train"] * 50 + ["test"] * 30) * 2
    (tmp_path / "source.json").write_text(json.dumps(source))
    plan, run = str(tmp_path / "plan.json"), str(tmp_path / "run")
    options = ("--candidates", "TS2Vec-LR", "--max_epochs", "1")
    for args in (
        ("plan", "--input", str(tmp_path / "source.json"), "--output", plan),
        ("select", "--input", str(tmp_path / "source.json"), "--plan", plan, "--output_dir", run, *options),
        ("report", "--run", run),
    ):
        result = CliRunner().invoke(cli, ["backtest", "classification", *args, "--json"])
        assert result.exit_code == 0, result.output
    report = load_child(result.stdout)["data"]["report"]
    assert "no common clock" not in report
    assert (
        "Training or validation of second falls in a period in which another timeline is tested." in report
    ) == overlap


@pytest.mark.parametrize("task, name", [("classification", "BRITS"), ("clustering", "TS2Vec-KMeans")])
def test_neural_candidates_learn_from_scaled_inputs(tmp_path, monkeypatch, task, name):
    from ai4ts.evaluation.sample_data import SampleSplit

    import pypots.sample_backtest.candidates as models

    y = np.tile([0, 1], 20)
    values = np.random.default_rng(0).normal(size=(40, 6, 3)) * [1, 100, 1] + [0, 5000, 0]
    values[:, :, 2] = np.nan  # A feature that training never observes.
    values[20:, 0, 2] = 7
    values[0, 0, 0] = np.nan
    train, held = SampleSplit(values[:20], y[:20]), SampleSplit(values[20:], y[20:])
    seen, inputs = [], models._inputs
    monkeypatch.setattr(models, "_inputs", lambda values, labels=None: seen.append(values) or inputs(values, labels))
    plan = {"protocol": task, "classes": [0, 1] if task == "classification" else [], "n_clusters": 2, "seed": 0}
    identity = {"max_epochs": 1, "device": "cpu"}
    prediction, details = models.fit_neural(name, train, held, plan, identity, {}, tmp_path, 60)
    fitted = len(seen)
    again = models.predict_neural({"method": name, **details}, train, held.values, plan, identity, tmp_path)
    np.testing.assert_array_equal(again.predictions, prediction.predictions)
    assert 0 < fitted < len(seen)
    for array in seen:
        assert abs(np.nanmean(array[:, :, 1])) < 1 and 0.5 < np.nanstd(array[:, :, 1]) < 2
        if len(array) and np.isfinite(array[:, 0, 2]).any():
            assert np.nanmax(array[:, :, 2]) == 7
    assert np.nanmean(train.values[:, :, 1]) > 4000  # The caller's split is untouched.


def test_a_report_says_which_training_the_budget_cut_short():
    from types import SimpleNamespace

    from pypots.forecasting.backtest.budget import budget_stop_lines, training_end

    def run(epochs, best, exceeded=True):
        model = SimpleNamespace(_epochs_completed=epochs, best_epoch=best, training_time_exceeded=exceeded)
        return training_end(model, 10), 10

    assert run(6, 6)[0] == {"epochs": 6, "best_epoch": 6, "budget_stopped": True}
    assert run(10, 10)[0]["budget_stopped"] is run(4, 2, exceeded=False)[0]["budget_stopped"] is False
    assert budget_stop_lines("A", [run(10, 10), run(4, 2, exceeded=False)]) == []
    (_, line) = budget_stop_lines("A", [run(6, 5)])
    assert "after 6 of 10 epochs; the best epoch was 5. It was still improving. A lower score does not" in line
    (_, line) = budget_stop_lines("A", [run(6, 1)])
    assert line.endswith("the best epoch was 1.")
    (_, line) = budget_stop_lines("A", [run(6, 6), run(10, 9), run(8, 2)])
    assert "2 of its 3 models (1 still improving)." in line


@pytest.mark.parametrize("task", ["classification", "clustering"])
def test_missing_manifest_values_is_input(tmp_path, task):
    source = tmp_path / "source.json"
    source.write_text("{}")
    args = ["backtest", task, "plan", "--input", str(source), "--output", str(tmp_path / "plan.json")]
    for mode in ([], ["--json"]):
        result = CliRunner().invoke(cli, [*args, *mode])
        assert result.exit_code == 1 and "values NPY file" in result.output
        if mode:
            item = load_child(result.stdout)["diagnostics"][0]
            assert item["category"] == item["cause"]["category"] == "INPUT"
            assert item["cause"]["origin"] == "ai4ts-cli"
