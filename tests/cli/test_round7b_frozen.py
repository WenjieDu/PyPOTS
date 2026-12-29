"""Real test-access refusals and direct attempt-option boundaries."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from ai4ts.evaluation.anomaly import build_plan
from ai4ts.evaluation.receipts import artifact_hashes, read_json, write_json
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.forecasting.backtest.attempts import require_selection_open
from tests.cli.test_round7b_fingerprints import _cli_refusal, _library_refusal
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, coverage_problems


def _ok(args):
    result = CliRunner().invoke(cli, list(map(str, args)))
    assert result.exit_code == 0, (result.output, result.exception)


def _rebind(run, name, value):
    write_json(run / name, value)
    record = read_json(run / "manifest.json")
    record["artifacts"] = artifact_hashes(run, ("manifest.json",))
    write_json(run / "manifest.json", record)


def _anomaly_run(root, mode):
    root.mkdir()

    def store(name, array):
        path = root / f"{name}.npy"
        np.save(path, array)
        return {"path": path.name, "rows": len(array), "sha256": sha256(path.read_bytes()).hexdigest()}

    values = np.sin(np.arange(24)[:, None] / 3)
    files = {"train": store("train", values), "val": store("val", values)}
    if mode == "point":
        truth = (np.arange(24) == 7).astype(int)
        files.update(
            test=store("test", values), val_truth=store("val_truth", truth), test_truth=store("test_truth", truth)
        )
    source = root / "source.json"
    write_json(source, {"mode": mode, "entities": {"series": files}})
    plan = root / "plan.json"
    write_json(plan, build_plan(source))
    run = root / "run"
    _ok(
        [
            "backtest",
            "anomaly",
            "select",
            "--input",
            source,
            "--plan",
            plan,
            "--output_dir",
            run,
            "--max_epochs",
            "1",
            "--window",
            "8",
            "--json",
        ]
    )
    return run


def test_frozen_producers(tmp_path):
    cases = set()

    def witness(document, name, variant, details=None):
        assert_produced(document, REGISTRY, name, variant, details=details)
        cases.add((name, variant))

    root = tmp_path / "empty"
    root.mkdir()
    for task in ([], ["imputation"], ["anomaly"], ["classification"], ["clustering"]):
        args = ["backtest", *task, "test", "--run", root]
        for flags, options in [
            (["--retry", "--exploratory"], ["--retry", "--exploratory"]),
            (["--reason", "wrong"], ["--reason"]),
            (["--retry", "--reason", "wrong"], ["--retry", "--reason"]),
        ]:
            witness(
                _cli_refusal([*args, *flags], expected=2),
                "TEST_ATTEMPT_OPTIONS_INVALID",
                "recover",
                {"options": options, "options_total": len(options)},
            )
        assert list(root.iterdir()) == []
    run = _anomaly_run(tmp_path / "unlabelled", "unlabelled")
    witness(
        _cli_refusal(["backtest", "anomaly", "test", "--run", run]),
        "TEST_LABELS_MISSING",
        "choice",
        {"mode": "unlabelled"},
    )
    run = _anomaly_run(tmp_path / "point", "point")
    original = read_json(run / "run.json")
    state = json.loads(json.dumps(original))
    state["identity"]["versions"]["pypots"] = "different"
    _rebind(run, "run.json", state)
    witness(
        _cli_refusal(["backtest", "anomaly", "test", "--run", run]),
        "TEST_RUNTIME_MISMATCH",
        "matching",
        {"dependency": "runtime"},
    )
    state = json.loads(json.dumps(original))
    state["identity"]["external"] = {"different": {}}
    _rebind(run, "run.json", state)
    witness(
        _cli_refusal(["backtest", "anomaly", "test", "--run", run]),
        "TEST_SETTINGS_MISMATCH",
        "recover",
        {"field": "external"},
    )
    state = json.loads(json.dumps(original))
    state["bootstrap"] = {"different": True}
    _rebind(run, "run.json", state)
    witness(
        _cli_refusal(["backtest", "anomaly", "test", "--run", run]),
        "TEST_SETTINGS_MISMATCH",
        "recover",
        {"field": "bootstrap"},
    )
    _rebind(run, "run.json", original)
    _ok(["backtest", "anomaly", "test", "--run", run, "--json"])
    before = (run / "manifest.json").read_bytes()
    witness(
        _library_refusal(lambda: require_selection_open(run)),
        "TEST_ALREADY_USED",
        "choice",
        {"path": "manifest.json", "test_access": "used"},
    )
    assert (run / "manifest.json").read_bytes() == before
    assert_producing_coverage(REGISTRY, cases, ["frozen_selection_test_access"])


@pytest.mark.parametrize(
    "version,status,reason,variant",
    [
        (1, "completed", "RUN_RECEIPT_LEGACY", "choice"),
        (2, "incomplete", "SELECTION_NOT_DONE", "blocked"),
        (3, "completed", "ANALYSIS_RECORD_INVALID", "restore"),
    ],
)
def test_upstream_run_receipts_both_modes(tmp_path, version, status, reason, variant):
    import ai4ts
    from ai4ts.tsa_cli_core import load_registry

    registry = load_registry(Path(ai4ts.__file__).with_name("reasons.json"))
    write_json(tmp_path / "manifest.json", {"version": version, "selection_status": status})
    result = _cli_refusal(["backtest", "show", "--run", tmp_path])
    assert_produced(result, registry, reason, variant, wrapped=True)
    assert result["diagnostics"][0]["category"] == "STATE"


def test_missing_run_manifest_both_modes(tmp_path):
    import ai4ts
    from ai4ts.tsa_cli_core import load_registry

    registry = load_registry(Path(ai4ts.__file__).with_name("reasons.json"))
    result = _cli_refusal(["backtest", "show", "--run", tmp_path])
    assert_produced(result, registry, "RUN_MANIFEST_MISSING", "restore", wrapped=True)


def test_frozen_ast_coverage():
    from tests.cli.round7b_frozen_coverage import snapshot

    package = Path(__file__).resolve().parents[2] / "pypots"
    actual, required = snapshot(package, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_frozen_sites.json").read_text())
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "frozen_selection_test_access" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems((package / path).read_text(), set(REGISTRY["reasons"]), required_lines=raises), (
            path
        )
