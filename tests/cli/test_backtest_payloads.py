"""Exercise the real backtest leaves and verify handoffs before comparing responses."""

import hashlib
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from filelock import FileLock

from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core

GOLDEN = Path(__file__).with_name("golden")
TASKS = {
    "forecast": ["--baselines_only"],
    "classification": ["--candidates", "TS2Vec-LR", "--bootstrap", "3", "--independent-samples"],
    "clustering": ["--candidates", "TS2Vec-KMeans"],
    "imputation": ["--bootstrap", "3", "--block", "1"],
    "anomaly": ["--window", "8", "--bootstrap", "3", "--block", "1"],
}
TRANSPORTS = ["in-process", "subprocess", "compact"]
RUN = Path("trial")
PLAN = Path("plan.json")


def _save(file, value):
    file.write_text(json.dumps(value), encoding="utf-8")


def _read(file):
    return json.loads(file.read_bytes())


def _digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _inputs(task, *, unlabelled=False):
    from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
    from ai4ts.evaluation.anomaly import build_plan

    source = Path("input.json")
    if task in ("classification", "clustering"):
        labels = np.arange(24) % 2
        np.save("x.npy", np.random.default_rng(7).normal(size=(24, 8, 1)) + 3 * labels[:, None, None])
        meta = {"values": "x.npy", "split": ["train"] * 20 + ["test"] * 4}
        if not unlabelled:
            meta["labels"] = labels.tolist()
        _save(source, meta)
    elif task == "anomaly":
        signal = np.sin(np.arange(24)[:, None] / 3)
        event = (np.arange(24) == 7).astype(int)
        values = {"train": signal, "val": signal + event[:, None] * 8}
        if not unlabelled:
            values.update(test=values["val"], val_truth=event, test_truth=event)
        series = {}
        for key, arr in values.items():
            file = Path(key + ".npy")
            np.save(file, arr)
            series[key] = {"path": file.name, "rows": len(arr), "sha256": _digest(file)}
        if not unlabelled:
            series["time_grid"] = {"cadence_seconds": 3600, "start": "2024-01-01T00:00:00Z"}
        _save(source, {"mode": "unlabelled" if unlabelled else "point", "entities": {"001": series}})
        _save(PLAN, build_plan(source))
    else:
        source = Path("input.csv")
        forecast = task == "forecast"
        t = np.arange(260 if forecast else 160)
        frame = pd.DataFrame({"001": np.sin(t), "y": 1.0 + t % 4})
        settings = {}
        if forecast:
            frame["time"] = pd.date_range("2024-01-01", periods=len(t), freq="6h")
            frame = pd.concat([frame.assign(sensor=k) for k in ("001", "010")])
            settings.update(horizon=2, targets=["y"], window_stride=2, timezone="UTC")
        frame.to_csv(source, index=False)
        plan = create_ingestion_plan(
            source,
            task="forecasting" if forecast else task,
            roles={
                "sample_id_col": "sensor" if forecast else None,
                "timestamp_col": "time" if forecast else None,
                "label_col": None,
                "feature_cols": ["001", "y"],
            },
            split_policy="entity_chronological" if forecast else "row_order",
            window_size=6 if forecast else 24,
            missing_rate=0.5,
            **settings,
        )
        assert plan["status"] == "ready", plan["errors"]
        _save(PLAN, plan)
    return source


def _identity(data, run, stage):
    assert data.get("stage") == stage
    if "run_dir" in data:
        assert data["run_dir"] == {"path": str(run), "base": "cwd"}
    for item in data.get("artifacts", []):
        file = Path(item["path"]["path"])
        assert item["path"]["base"] == ("absolute" if file.is_absolute() else "cwd")
        if item["role"] == "data":
            assert file.is_absolute() and file.name == "entities.csv"
        elif data.get("exploratory"):
            attempt = _read(run / "manifest.json")["test_access"][-1]
            assert file == run / attempt["directory"] / "test.json"
            assert attempt["artifacts"]["test.json"] == _digest(file)
        elif item["role"] == "report":
            assert file == Path("report.md")
        elif item["role"] == "plan":
            assert file == PLAN
        else:
            assert file.parent == run and file.name in ("selection.json", "manifest.json", "test.json", "estimate.json")
        assert item["exists"] == file.is_file()
        if item["exists"]:
            assert item["bytes"] == file.stat().st_size and item["sha256"] == _digest(file)
        else:
            assert not item["usable"] and "bytes" not in item and "sha256" not in item
    if stage == "planned":
        assert data["counts"] == {k: len(v) for k, v in _read(PLAN)["roles"].items()}
    elif stage == "estimated":
        assert _read(run / "estimate.json")["status"] == stage
    elif stage == "selecting":
        assert _read(run / "run.json")["identity"]["plan_sha256"] == _digest(run / "plan.json")
        assert json.loads((run / "progress.jsonl").read_text().splitlines()[0])["event"] == "selection_started"
    elif stage:
        m = _read(run / "manifest.json")
        assert m["selection_status"] == "completed"
        assert m["task"] == _read(run / "run.json")["task"]
        assert m["artifacts"]["selection.json"] == _digest(run / "selection.json")
        selected = _read(run / "selection.json")
        assert {"budget_seconds", "budget_used_seconds", "remaining_seconds"} <= selected["budget"].keys()
        if (run / "progress.jsonl").exists():
            for line in (run / "progress.jsonl").read_text().splitlines():
                assert {"budget_seconds", "budget_used_seconds", "remaining_seconds"} <= json.loads(line).keys()
        if stage == "tested":
            assert _read(run / "test.json")["status"] == "tested"
            a = m["test_access"][m["active_test"]]
            assert a["status"] == "completed" and not a.get("exploratory")
            assert a["selection_sha256"] == m["artifacts"]["selection.json"]
            assert a["artifacts"]["test.json"] == _digest(run / "test.json")
            assert _read(run / "test.json")["selected_method"] == selected["selected_method"]
        else:
            assert m["active_test"] is None
            assert selected["status"] in (
                ("selected", "baseline_selected", "model_selected") if stage == "selected" else (stage,)
            )


def _normalized(value):
    if isinstance(value, list):
        return [_normalized(v) for v in value]
    if isinstance(value, dict):
        if "argv" in value:
            value = {**value, "command": core.display(_normalized(value["argv"]))}
        return {
            k: (
                "<identity>"
                if k in ("sha256", "bytes")
                else "<time>"
                if k in ("elapsed_seconds", "budget_used_seconds", "remaining_seconds")
                else _normalized(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, str):
        return value.replace(str(Path.cwd()), "<cwd>")
    return value


def _show_step(doc, section, offset=None, *, run=RUN):
    (step,) = doc["next_steps"]
    assert step["requires_approval"] is False and step["why"].strip()
    argv = ["pypots-cli", "backtest", "show", "--run", str(run), "--section", section]
    if offset is not None:
        argv.extend(["--offset", str(offset)])
    assert step["argv"] == [*argv, "--json"]
    return step


def _golden(name, doc):
    from golden_index import assert_golden

    assert_golden(GOLDEN / (name + ".json"), _normalized(doc))


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("task", TASKS)
def test_backtest_payload(tmp_path, monkeypatch, task, transport):
    monkeypatch.chdir(tmp_path)
    if transport == "compact":
        monkeypatch.setattr(core, "render", partial(core.render, bound=128))
    prefix = ["backtest"] + ([] if task == "forecast" else [task])
    sample = task in ("classification", "clustering")
    source = _inputs(task)
    ref = ["--run", RUN]
    inputs = ["--input", source, "--plan", PLAN, "--max_epochs", "1"]
    select = [*inputs, "--output_dir", RUN, *TASKS[task]]
    plan = ["--input", source, "--output", PLAN, *(["--n_clusters", "2"] if task == "clustering" else [])]
    test = [*ref, *(["--bootstrap", "3", "--block", "1"] if task == "forecast" else [])]
    report = [*ref, "--output", "report.md"]

    def call(verb, variant, stage, *options, error=False, golden=False):
        args = [*prefix, verb, *map(str, options), "--json"]
        from tsa_cli_matrix import witness

        if error:
            level = {
                "plan": 0,
                "select": 1,
                "show": 1,
                "test": 2,
                "verify": 3,
                "report": 1 if sample else 4,
                "status": 5,
            }[verb]
            variant = f"E{level}-{variant}"
        with witness(variant, transport):
            if transport == "subprocess":
                result = subprocess.run(
                    [sys.executable, "-c", "from pypots.cli.pypots_cli import main; main()", *args],
                    capture_output=True,
                    timeout=600,
                    check=False,
                )
                raw, code = result.stdout, result.returncode
            else:
                result = CliRunner().invoke(cli, args)
                raw, code = result.stdout_bytes, result.exit_code
        assert raw, result.stderr
        doc = core.load_child(raw)
        assert doc["command"] == " ".join([*prefix, verb]) and doc["payloads"] == 1
        assert (code, doc["status"]) == (int(error), "error" if error else "ok"), (variant, doc)
        if transport == "compact":
            shown = json.loads(raw)
            assert not shown["complete"] and shown["data"] == {}
        run = (
            Path(args[args.index("--run") + 1])
            if "--run" in args
            else Path(args[args.index("--output_dir") + 1])
            if "--output_dir" in args
            else RUN
        )
        data = doc["data"]
        _identity(data, run, stage)
        if error:
            assert not doc["next_steps"]
        if golden:
            _golden(f"{task}-{verb}-{doc['status']}", doc)
        return doc

    if sample:
        call("plan", "invalid-plan", None, *plan, "--embargo", 1, error=True, golden=True)
        call("plan", "planned", "planned", *plan, golden=True)
    if task == "forecast":
        call("status", "missing", None, *ref, golden=True)
        RUN.mkdir()
        assert call("status", "empty", None, *ref, golden=True)["data"]["process"]["state"] == "not_started"
        configs = Path("configs")
        configs.mkdir()
        # Invalid overrides exercise both cuts without fitting a bank of models.
        names = "FITS,TEFN,MixLinear,LIFTS,MICN,FiLM,SegRNN,TimeMixer,TimesNet"
        for name in names.split(","):
            _save(configs / f"{name}.json", {"training": {"epoch": 1}})
        many = [*inputs, "--configs", configs, "--candidates", names]
        estimate = call(
            "select",
            "estimated",
            "estimated",
            *many,
            "--output_dir",
            RUN,
            "--estimate_only",
        )
        assert estimate["data"]["pages"][0]["next_offset"] == 6 and not estimate["next_steps"]
        assert estimate["data"]["notes"] and "--" not in json.dumps(estimate["data"]["notes"])
        assert len(_read(RUN / "estimate.json")["candidates"]) == estimate["data"]["pages"][0]["total"] > 6
        call("status", "estimated", "estimated", *ref)
        preview = call("select", "preview", "selected", *many, "--output_dir", "preview")
        assert preview["data"]["previews"][0]["total"] > len(preview["data"]["validation"]) == 18
        step = _show_step(preview, "validation", 0, run="preview")
        call("show", "preview-page", "selected", *step["argv"][3:-1])
    broken = Path("invalid")
    broken.mkdir()
    for filename in ("plan.json", "manifest.json"):
        (broken / filename).write_text("{")
    call("select", "invalid-plan", None, *select, "--plan", broken / "plan.json", error=True, golden=True)
    for verb in ["show", "verify", "report", "test"] + (["status"] if task == "forecast" else []):
        call(
            verb,
            "invalid-run",
            None,
            "--run",
            broken,
            *(["--output", "report.md"] if verb == "report" else []),
            error=True,
            golden=True,
        )
    selected = call("select", "selected", "selected", *select, golden=True)["data"]
    assert selected["selected_method"]
    if task == "imputation":
        assert [r["feature"] for r in selected["candidates"][0]["score"]["per_feature"]] == ["001", "y"]
    call("show", "summary", "selected", *ref, golden=True)
    call("show", "validation", "selected", *ref, "--section", "validation")
    untested = call("show", "untested", "selected", *ref, "--section", "test")
    assert not untested["next_steps"] and not untested["questions"]
    view = untested["data"]
    assert not view["test_used"] and "comparisons" not in view and "rows" not in view
    call("verify", "selected", "selected", *ref, golden=True)
    call("report", "selected", "selected", *report, golden=True)
    if task == "forecast":
        call("status", "finished-selected", "selected", *ref)
        _progress(call)
    if not sample:
        call("report", "checked", "selected", *report, "--check")
        Path("report.md").unlink()
        missing = call("report", "missing-report", "selected", *report, "--check", error=True)["data"]
        assert not missing["artifacts"][-1]["exists"] and missing["checks"][0]["state"] == "findings"
    if sample or task == "anomaly":
        assert call("report", "inline", "selected", *ref)["data"]["report"]
    tested = call("test", "tested", "tested", *test, golden=True)["data"]
    assert tested["test_used"] and tested["test_accesses"] == 1 and not tested["exploratory"]
    retry = call("test", "used", "tested", *test, error=True)["data"]
    assert retry["test_used"] and not retry["retry_allowed"]
    call("show", "test", "tested", *ref, "--section", "test")
    verified = call("verify", "tested", "tested", *ref)
    if task == "forecast":
        _show_step(verified, "test")
    call("report", "tested", "tested", *report)
    if task == "forecast":
        call("status", "finished-tested", "tested", *ref)
        call("report", "validation-only", "tested", *report, "--validation-only")
        call("show", "entities", "tested", *ref, "--section", "entities")
        legacy = Path("legacy")
        shutil.copytree(RUN, legacy)
        options = ["--exploratory", "--reason", "Check the frozen selection."]
        explored = call("test", "exploratory", "tested", *test, *options)
        assert explored["data"]["exploratory"] and explored["data"]["test_accesses"] == 2
        assert not explored["next_steps"]
        _pages(call)
        manifest = _read(legacy / "manifest.json")
        manifest.pop("test_attempt_version")
        attempt = manifest["test_access"][0]
        del attempt["number"], attempt["mode"], manifest["forecast_protocol"]["test"]
        for name in attempt["artifacts"]:
            (legacy / name).unlink()
            del manifest["artifacts"][name]
        manifest["active_test"] = None
        _save(legacy / "manifest.json", manifest)
        lost = call("test", "legacy-exploratory", None, "--run", legacy, *test[2:], *options)
        assert not lost["next_steps"]
        warning = lost["diagnostics"][0]
        assert warning["severity"] == "warning" and "stage withheld" in warning["message"]
        assert warning["reason"] == "BACKTEST_RECORD_INVALID" and warning["category"] == "STATE"
        assert warning["details"] == {"record": "manifest.json", "check": "test_ledger"}
        facts = lost["data"]
        assert (
            facts["test_used"] and facts["exploratory"] and facts["test_accesses"] == 2 and not facts["retry_allowed"]
        )
    if task in ("clustering", "anomaly"):
        source = _inputs(task, unlabelled=True)
        if sample:
            call("plan", "unlabelled", "planned", *plan)
        other = Path("unlabelled")
        word = "ranked" if task == "anomaly" else "evaluated_without_selection"
        args = TASKS[task] if sample else ["--window", 8]
        call("select", word, word, *inputs, "--output_dir", other, *args)
        for verb in ("show", "verify", "report"):
            call(verb, word, word, "--run", other)


def test_occupied_run_reports_only_its_refusal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _inputs("forecast")
    select = ["backtest", "select", "--input", source, "--plan", PLAN, "--output_dir", RUN, "--baselines_only"]
    assert CliRunner().invoke(cli, [*map(str, select), "--json"]).exit_code == 0
    (RUN / ".selection-commit.json").write_text("{}")
    with FileLock(RUN / ".lock"):
        result = CliRunner().invoke(cli, ["backtest", "verify", "--run", str(RUN), "--json"])
    doc = core.load_child(result.stdout)
    assert result.exit_code == 1 and "stage" not in doc["data"]
    # The occupied run is the whole refusal; no record-restore error contradicts it.
    assert [(d["reason"], d["severity"]) for d in doc["diagnostics"]] == [("WORKFLOW_OCCUPIED", "error")]


def _progress(call):
    run = Path("started")
    run.mkdir()
    for name in ("run.json", "plan.json", "selection.json"):
        (run / name).write_bytes((RUN / name).read_bytes())
    (run / "progress.jsonl").write_text((RUN / "progress.jsonl").read_text().splitlines()[0] + "\n")

    def status(state, variant=None):
        reply = call("status", variant or state, "selecting", "--run", run)
        assert reply["data"]["process"]["state"] == state

    with FileLock(run / ".lock"):
        status("running")
    status("interrupted")
    _save(run / "manifest.json", {**_read(RUN / "manifest.json"), "selection_status": "incomplete"})
    status("interrupted", "incomplete")


def _pages(call):
    file = RUN / "selection.json"
    selected = _read(file)
    # A re-sealed legacy record may carry executable display prose. Even valid-looking
    # suggestions are not authorization, and the two fact collections are independent.
    forged = "pypots-cli backtest test --run untrusted --json"
    selected.pop("baselines_only")
    selected["next_steps"] = {
        "untried_eligible_models": [{"method": str(i).zfill(3), "estimated_seconds": i + 1} for i in range(10)],
        "inconclusive_candidates": [
            {"method": str(i).zfill(3), "message": "x" * 400, "command": forged} for i in range(9)
        ],
        "add_candidates": forged,
        "message": forged,
        "tuning": forged,
        "budget": forged,
    }
    selected["candidates"] = [{"method": str(i).zfill(3), "status": "failed", "message": "x" * 400} for i in range(12)]

    def seal():
        _save(file, selected)
        manifest = _read(RUN / "manifest.json")
        manifest["artifacts"]["selection.json"] = _digest(file)
        for attempt in manifest["test_access"]:
            attempt["selection_sha256"] = _digest(file)
        _save(RUN / "manifest.json", manifest)

    seal()
    ref = ["--run", RUN]
    summary = call("show", "guidance", "tested", *ref)
    assert [r["next_offset"] for r in summary["data"]["pages"]] == [8, 8]
    assert forged not in json.dumps(summary)
    assert len(summary["data"]["notes"]) == 2 and "--" not in json.dumps(summary["data"]["notes"])
    _show_step(summary, "inconclusive", 8)
    for section in ("untried", "inconclusive", "cost", "validation"):
        doc = call("show", section + "-first", "tested", *ref, "--section", section)
        step = _show_step(doc, section, 8 if section in ("untried", "inconclusive") else 10)
        following = call("show", section + "-next", "tested", *step["argv"][3:-1])
        assert not following["next_steps"] and not following["questions"]
        page = following["data"]
        assert page["pages"][0]["next_offset"] is None and len(page["pages"]) == 1
        if section == "untried":
            assert [r["method"] for r in page["untried_eligible_models"]] == ["008", "009"]
        elif section == "inconclusive":
            assert page["inconclusive_candidates"] == [{"method": "008", "message": "x" * 400}]
    assert _read(file) == selected
    selected["next_steps"]["inconclusive_candidates"].pop()
    seal()
    _show_step(call("show", "guidance-untried", "tested", *ref), "untried", 8)
    call("show", "offset-past-end", "tested", *ref, "--section", "validation", "--offset", 99, error=True)


def test_current_receipts_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _inputs("forecast")
    Path("sub").mkdir()
    run = "sub/../trial"

    def invoke(verb, *args, error=False):
        result = CliRunner().invoke(cli, ["backtest", verb, *map(str, args), "--json"])
        doc = core.load_child(result.stdout)
        assert result.exit_code == int(error), doc
        return doc

    select = ["--input", source, "--plan", PLAN, "--max_epochs", 1, "--output_dir", run, "--baselines_only"]
    data = invoke("select", *select)["data"]
    assert data["run_dir"] == {"path": str(RUN.absolute()), "base": "absolute"}
    assert data["artifacts"][0]["path"] == {"path": str(RUN.absolute() / "selection.json"), "base": "absolute"}
    assert invoke("select", *select, error=True)["data"] == {}
    ref = ["--run", run]
    assert invoke("show", *ref, "--section", "validation")["data"]["stage"] == "selected"
    test = RUN / "test.json"
    manifest = RUN / "manifest.json"
    test.write_text("unbound")
    assert invoke("status", *ref)["data"]["stage"] == "selected"
    test.unlink()
    untested = manifest.read_bytes()
    invoke("test", *ref, "--bootstrap", 3, "--block", 1)
    tested = manifest.read_bytes()
    receipt = test.read_bytes()

    def refused(record=None, check=None):
        before = manifest.read_bytes()
        for verb in ("status", "show"):
            response = invoke(verb, *ref, error=True)
            assert response["diagnostics"] and "stage" not in response["data"]
            assert not response["next_steps"]
            assert "test_used" not in response["data"]
            if verb == "status" and record:
                (issue,) = response["diagnostics"]
                assert issue["severity"] == "error" and issue["reason"] == "BACKTEST_RECORD_INVALID"
                assert issue["details"] == {"record": record, "check": check}
        assert manifest.read_bytes() == before

    for key, value in (
        ("active_test", 1),
        ("active_test", None),
        ("active_test", False),
        ("test_attempt_version", True),
        ("selection_status", "incomplete"),
    ):
        _save(manifest, {**json.loads(tested), key: value})
        refused()
    for change in (
        {"selection_sha256": "0" * 64},
        {"number": 2},
        {"exploratory": True},
        {"directory": ".test-attempts/2"},
    ):
        m = json.loads(tested)
        m["test_access"][0].update(change)
        _save(manifest, m)
        refused("manifest.json", "test_ledger")
    manifest.write_bytes(tested)
    test.unlink()
    refused()
    test.write_bytes(receipt + b" ")
    refused("test.json", "test_receipt")
    malformed = json.loads(receipt)
    first = next(iter(malformed["selected"]["metrics"]["per_entity"].values()))
    first["entity"] = "spoofed"
    for bad in (
        {"selected_method": "another"},
        {"selected": {}},
        {"status": "selected"},
        {"non_selected_candidates": {"another": {}}},
        malformed,
    ):
        _save(test, {**json.loads(receipt), **bad})
        m = json.loads(tested)
        m["artifacts"]["test.json"] = m["test_access"][0]["artifacts"]["test.json"] = _digest(test)
        _save(manifest, m)
        refused()
    selection = RUN / "selection.json"
    original = _read(selection)
    _save(selection, {**original, "selected_method": "unknown"})
    m = json.loads(untested)
    m["artifacts"]["selection.json"] = _digest(selection)
    _save(manifest, m)
    refused("selection.json", "selection")
    # Digest-consistent selections whose published budget, validation or cost values have the wrong type.
    failed = {"method": "DLinear/v1", "status": "failed", "message": "failed"}
    for bad in (
        {"budget": {**original["budget"], "training_seconds_used": "not-a-number"}},
        {"candidates": [{**failed, "epochs": "three", "still_improving": "yes", "stop_reason": 42}]},
        {"candidates": [{**failed, "seconds_per_epoch": "fast"}]},
        {"candidates": [{**failed, "validation": {"macro_mae": None, "macro_rmse": "not-a-number"}}]},
    ):
        _save(selection, {**original, **bad})
        m = json.loads(untested)
        m["artifacts"]["selection.json"] = _digest(selection)
        _save(manifest, m)
        refused("selection.json", "selection")
    _save(RUN / "estimate.json", {"status": "estimated"})
    refused("selection.json", "selection")
    (RUN / "plan.json").write_text("{}")
    refused("plan.json", "binding")


def test_keyed_rows_preserve_source_identity():
    from pypots.cli.backtest.payloads import task_result

    metrics = {"hits": {"010": False, "001": True, "1": False}}
    row = {"method": "001", "status": "evaluated", "metrics": metrics}
    result = task_result({"candidates": [row], "comparison": {}}, "anomaly")
    assert result["comparisons"] == []
    assert result["candidates"][0]["score"]["hits"] == [
        {"entity": "010", "hit": False},
        {"entity": "001", "hit": True},
        {"entity": "1", "hit": False},
    ]
    with pytest.raises(ValueError, match="method"):
        task_result({"candidates": [row, row]}, "anomaly")
    with pytest.raises(ValueError, match="feature identity"):
        task_result({"candidates": [{**row, "score": {"per_feature": {"001": {"feature": "1"}}}}]}, "imputation")


def test_unstable_configs_exclude_credentials():
    from pypots.cli.backtest.payloads import task_result

    config = {"model": "example", "details": [{"api-key": "private", "password": "private", "token": "private"}]}
    result = task_result({"candidates": [{"method": "001", "status": "failed", "config": config}]}, "anomaly")
    assert result["candidate_details"] == [{"method": "001", "config": {"model": "example", "details": [{}]}}]


def test_interrupted_writer_only_identifies_its_own_result(tmp_path, monkeypatch):
    from pypots.forecasting.backtest import selection

    def interrupted(*args, **kwargs):
        raise OSError("Interrupted before sealing")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(selection, "write_manifest", interrupted)
    args = [
        "backtest",
        "select",
        "--input",
        str(_inputs("forecast")),
        "--plan",
        str(PLAN),
        "--output_dir",
        str(RUN),
        "--baselines_only",
        "--json",
    ]
    result = CliRunner().invoke(cli, args)
    doc = core.load_child(result.stdout)
    assert doc["status"] == "error"
    _identity(doc["data"], RUN, "selecting")
    (item,) = doc["data"]["artifacts"]
    assert item["role"] == "incomplete_result" and item["access"] == "left" and not item["usable"]
    assert core.load_child(CliRunner().invoke(cli, args).stdout)["data"] == {}


@pytest.mark.parametrize("run", ["-sensor 'one'", "sensor 'two'"])
def test_forecast_inspection_keeps_run_as_one_operand(tmp_path, monkeypatch, run):
    monkeypatch.chdir(tmp_path)
    source = _inputs("forecast")
    args = [
        "backtest",
        "select",
        "--input",
        str(source),
        "--plan",
        str(PLAN),
        f"--output_dir={run}",
        "--baselines_only",
        "--json",
    ]
    picked = CliRunner().invoke(cli, args)
    assert picked.exit_code == 0, picked.output
    doc = core.load_child(picked.stdout)
    (step,) = doc["next_steps"]
    operand = [f"--run={run}"] if run.startswith("-") else ["--run", run]
    assert step["argv"] == ["pypots-cli", "backtest", "show", *operand, "--section", "summary", "--json"]
    assert step["requires_approval"] is False and step["why"]
    read = CliRunner().invoke(cli, step["argv"][1:])
    assert read.exit_code == 0 and not core.load_child(read.stdout)["next_steps"]
    assert not _read(Path(run) / "manifest.json")["test_access"]
