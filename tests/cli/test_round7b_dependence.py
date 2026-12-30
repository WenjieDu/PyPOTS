"""Real bootstrap library refusals and existing direct Click option boundaries."""

import json
from pathlib import Path

from pypots.forecasting.backtest.heldout import validate_bootstrap
from pypots.sample_backtest.run import select
from tests.cli.test_round7b_fingerprints import _cli_refusal, _library_refusal
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, coverage_problems


def test_dependence_producers(tmp_path):
    cases = set()
    reason = "BOOTSTRAP_DECLARATION_INVALID"
    actual = _library_refusal(lambda: validate_bootstrap({}, replicates=0, block="2"))
    assert_produced(
        actual,
        REGISTRY,
        reason,
        "correct",
        details={"field": "replicates", "check": "positive_integer", "task": "forecasting"},
    )
    cases.add((reason, "correct"))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": "timeseries-sample-plan-v1", "protocol": "clustering", "seed": 2024}))
    source = tmp_path / "source.json"
    source.write_text("{}")
    output = tmp_path / "run"
    actual = _library_refusal(lambda: select(source, plan, output, task="clustering", bootstrap=1))
    assert_produced(
        actual, REGISTRY, reason, "correct", details={"field": "bootstrap", "check": "task", "task": "clustering"}
    )
    assert not output.exists()
    assert_producing_coverage(REGISTRY, cases, ["dependence"])

    output.mkdir()
    for value in ("0", "-1", "nan"):
        doc = _cli_refusal(["backtest", "test", "--run", output, "--bootstrap", value], expected=2)
        error = doc["diagnostics"][0]
        assert error["origin"] == "pypots-cli" and error["category"] == "USAGE"
        assert error["target"] == "--bootstrap" and "reason" not in error
    doc = _cli_refusal(
        [
            "backtest",
            "clustering",
            "select",
            "--input",
            source,
            "--plan",
            plan,
            "--output_dir",
            output,
            "--candidates",
            "X",
            "--bootstrap",
            "2",
        ],
        expected=2,
    )
    assert doc["diagnostics"][0]["category"] == "USAGE"


def test_dependence_ast_coverage():
    from tests.cli.round7b_dependence_coverage import snapshot

    package = Path(__file__).resolve().parents[2] / "pypots"
    actual, required = snapshot(package, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_dependence_sites.json").read_text())
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "dependence" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems((package / path).read_text(), set(REGISTRY["reasons"]), required_lines=raises), (
            path
        )
