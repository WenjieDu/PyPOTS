"""Exercise all training presentations through the actual command root."""

import hashlib
import json
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core
from tests.cli.payload_runner import replace_output, run_payload

MODEL = {"n_steps": 4, "n_features": 2, "n_heads": 1, "d_k": 4, "d_v": 4, "d_model": 4, "n_layers": 1, "d_ffn": 8}
FIT = {"epochs": 1, "batch_size": 4, "verbose": False}
PREDICT = "predict --model_path model.pypots --test_set test.h5"
EVALUATE = "evaluate --predictions pred.h5 --ground_truth test.h5 --task "
ROOT = "benchmark --config config.json --artifacts_dir run"
CASES = {
    "save": "train --config config.json --seed 12",
    "no-save": "train --config config.json",
    "bad-train": "train --config config.json",
    "bad-fit": "train --config config.json",
    "bad-h5-write": PREDICT + " --output out.h5",
    "bad-json-write": EVALUATE + "imputation --output scores.json",
    "bad-search": "hpo --config config.json",
    "bad-alias": "tune --config config.json",
    "empty-scores": "benchmark --config config.json",
    "summary": PREDICT,
    "predict": PREDICT + " --output out.h5",
    "bad-predict": PREDICT + " --output test.h5",
    "imputation": EVALUATE + "imputation --output scores.json",
    "scaled": EVALUATE + "imputation --output scores.json",
    "forecast": EVALUATE + "forecasting",
    "future": EVALUATE + "forecasting",
    "units": EVALUATE + "forecasting",
    "classes": EVALUATE + "classification",
    "one-class": EVALUATE + "classification",
    "labeled": EVALUATE + "clustering",
    "unlabeled": EVALUATE + "clustering",
    "points": EVALUATE + "anomaly_detection",
    "unknown": EVALUATE + "anomaly_detection",
    "bad-evaluate": EVALUATE + "forecasting --output old.json",
    "study": "hpo --config config.json",
    "alias": "tune --config config.json",
    "bad-hpo": "hpo --config config.json",
    "bad-tune": "tune --config config.json",
    "simple": "benchmark --config config.json --output out.json",
    "neural": ROOT,
    "mixed": ROOT,
    "bad-all": ROOT,
    "bad-duplicate": "benchmark --config config.json",
    "bad-fast": "benchmark --config config.json",
}
GOLDENS = {"no-save", "predict", "scaled", "one-class", "unknown", "mixed", "bad-all", "bad-duplicate", "bad-hpo"}


def _h5(name, **data):
    with h5py.File(name, "w") as f:
        for key, value in data.items():
            f[key] = value


def _fixture(case):
    x = np.arange(1, 33, dtype=np.float32).reshape(4, 4, 2)
    a = x.copy()
    a[:, 1, 0] = np.nan
    _h5("train.h5", X=x)
    _h5("test.h5", X=a, X_ori=x)
    cfg = {
        "task": "imputation",
        "device": "cpu",
        "model": dict(MODEL, name="SAITS"),
        "training": dict(FIT),
        "data": {"train_set": "train.h5", "val_set": "test.h5", "test_set": "test.h5"},
    }
    if case == "save":
        cfg["training"].update(saving_path="fit", model_saving_strategy="best")
    if case == "bad-fit":
        cfg["model"]["n_features"] = 3
    if case in ("bad-train", "bad-search", "bad-alias"):
        cfg["seed"] = True
    if case in ("study", "alias", "bad-hpo", "bad-tune"):
        cfg["seed"] = 17
        cfg["tuner"] = {"n_trials": 2, "timeout": 0 if case.startswith("bad-") else None}
        cfg["search_space"] = {
            "n_layers": {"type": "int", "low": 1, "high": 1},
            "lr": {"type": "float", "low": 0.001, "high": 0.001},
            "d_model": {"type": "categorical", "choices": [4]},
        }
    if CASES[case].startswith("benchmark"):
        good, bad = {"name": "Mean"}, {"name": "SAITS"}
        cfg["models"] = {
            "simple": [good],
            "empty-scores": [good],
            "mixed": [bad, good],
            "bad-duplicate": [good, good],
            "neural": [good, dict(bad, params=dict(MODEL, **FIT))],
        }.get(case, [bad])
    if case == "empty-scores":
        cfg["metrics"] = []
    Path("config.json").write_text(core.encode(cfg))
    if CASES[case].startswith("predict"):
        from pypots.imputation import SAITS

        SAITS(**MODEL, **FIT, device="cpu").save("model.pypots")
    if case in ("imputation", "scaled", "bad-json-write"):
        _h5("pred.h5", imputation=x + 1)
    if case == "scaled":
        from ai4ts.data_protocols.preparation.scaling import fit_scaler, state_sha256

        state = fit_scaler([[1, 3], [3, 7]], [1, "1"])
        with h5py.File("test.h5", "a") as f:
            f.attrs["scaler_state"] = core.encode(state)
            f.attrs["pypots_binding"] = core.encode(
                {
                    "preprocessing": "standard-v1",
                    "scaler_sha256": state_sha256(state),
                    "feature_columns": state["feature_columns"],
                }
            )
    if case in ("forecast", "future", "bad-evaluate"):
        _h5("pred.h5", forecasting=x[:1] if case == "bad-evaluate" else x)
        _h5("test.h5", X_pred=x + 1 if case != "future" else x * np.nan)
        Path("old.json").write_text("old")
    if case == "units":
        from pypots.cli.data import prepare_with_pipeline
        from pypots.data.saving.h5 import save_bound_predictions
        from pypots.utils.logging import logger

        source = Path("source.csv")
        source.write_text("a,b\n" + "".join(f"{i},{2 * i}\n" for i in range(48)))
        prepare_with_pipeline(
            source,
            "truth.h5",
            task="forecasting",
            set_type="train",
            missing_rate=0.25,
            window_size=8,
            seed=2024,
            logger=logger,
            schema_mapping={"feature_cols": ["a", "b"]},
            preprocessing="standard-v1",
            n_pred_steps=2,
            target_features=["b", "a"],
            feature_units={"a": "m", "b": "s"},
        )
        Path("truth.h5").replace("test.h5")
        with h5py.File("test.h5") as f:
            pred = f["X_pred"][:] + 1
        save_bound_predictions({"forecasting": pred}, "pred.h5", "test.h5")
    y = np.array([0, 1, 1, 0])
    prob = np.array([0.1, 0.6, 0.9, 0.7])
    if case in ("classes", "one-class"):
        _h5("pred.h5", classification_proba=prob)
        _h5("test.h5", y=y if case == "classes" else y * 0)
    if case in ("labeled", "unlabeled"):
        _h5("pred.h5", clustering=y)
        if case == "labeled":
            _h5("test.h5", y=y)
    if case in ("points", "unknown"):
        _h5("pred.h5", anomaly_detection=y[None, :], anomaly_score=prob[None, :])
        _h5("test.h5", **({"anomaly_y": y[None, :]} if case == "points" else {"X": x[:1]}))


def _check(case, doc):
    data = doc["data"]
    failed = case.startswith("bad-")
    assert doc["status"] == ("error" if failed else "ok"), doc
    files = data.get("artifacts", [])
    paths = []
    for row in files:
        path = Path(row["path"]["path"])
        assert row["path"]["base"] == "cwd" and not path.is_absolute()
        assert path.is_file() and row["exists"] and path not in paths
        paths.append(path)
        if "sha256" in row or "bytes" in row:
            assert (
                row["bytes"] == path.stat().st_size and row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            )
        if failed:
            assert row["access"] == "left" and not row["usable"]
        if row["role"] in ("failure", "worker_log"):
            assert not row["usable"]
    if failed:
        assert not data.keys() - {"artifacts"}
        if case == "bad-all":
            assert paths == [Path("run/failures.json"), Path("run/results.json")]
        elif case == "bad-json-write":
            assert paths == [Path("scores.json")]
        elif case == "bad-h5-write":
            assert paths == [Path("out.h5")]
        elif case in ("bad-tune", "bad-hpo", "bad-fit"):
            assert paths == [Path("training.log")]
        else:
            assert not paths
        if case == "bad-evaluate":
            assert Path("old.json").read_text() == "old"
        return
    assert files
    if doc["command"] == "train":
        assert data["model"] == "SAITS" and data.get("seed") == (12 if case == "save" else None)
        models = [p for p, r in zip(paths, files) if r["role"] == "model"]
        assert models == list(Path("fit").glob("*/SAITS.pypots")) and len(models) == int(case == "save")
    if doc["command"] == "predict":
        rows = data["predictions"]
        assert [r["role"] for r in files] == ["model", "input"] + ["predictions"] * (case == "predict")
        assert len(rows) > 1 and len({r["key"] for r in rows}) == len(rows)
        if case == "predict":
            with h5py.File("out.h5") as f:
                assert f.attrs["input_sha256"] == files[1]["sha256"]
                assert all(list(f[r["key"]].shape) == r["shape"] for r in rows)
    if doc["command"] == "evaluate":
        metrics = data["metrics"]
        scores = metrics["scores"]
        assert len({s["metric"] for s in scores}) == len(scores)
        if case == "scaled":
            items = metrics["per_feature"]
            assert [v["feature"] for v in items] == ["1", "1"]
            assert [v["feature_json"] for v in items] == ["1", '"1"']
            assert items[1]["raw"] is None and items[1]["standardized"] is None
            assert [v["feature"] for v in json.loads(Path("scores.json").read_text())["per_feature"]] == [1, "1"]
        if case == "units":
            assert [v["feature_json"] for v in metrics["per_target"]] == ['"b"', '"a"']
            assert [v["unit"] for v in metrics["per_target"]] == ["s", "m"]
            assert metrics["per_target"][0]["raw"][1]["unit"] == "(s)^2"
            assert "feature_semantics" in data["unstable"] and "sha256" in files[0]
        if case == "unknown":
            assert scores == [] and metrics["status"] == "not_evaluated"
        if case in ("one-class", "unlabeled"):
            assert any(r["value"] is None and r["reason"] for r in scores)
    if doc["command"] in ("hpo", "tune"):
        trials = data["trials"]
        assert [t["number"] for t in trials] == [0, 1]
        winner = trials[data["best_trial_number"]]
        assert winner["status"] == "COMPLETE" and winner["metric"] == min(t["metric"] for t in trials)
        for trial in trials:
            assert trial["params"] == [
                {"parameter": "n_layers", "kind": "int", "integer": 1},
                {"parameter": "lr", "kind": "float", "number": 0.001},
                {"parameter": "d_model", "kind": "categorical", "value_json": "4"},
            ]
    if doc["command"] == "benchmark":
        candidates = data["candidates"]
        assert [c["model"] for c in candidates] == [
            v["name"] for v in json.loads(Path("config.json").read_text())["models"]
        ]
        if case == "empty-scores":
            assert candidates[0]["metrics"] == {"scores": []}
        if case == "mixed":
            assert candidates[0] == {"model": "SAITS", "status": "failed"}
            assert candidates[1]["model"] == "Mean" and candidates[1]["status"] == "completed"
            failed_work = json.loads(Path("run/failures.json").read_bytes())
            assert set(failed_work) == {"SAITS"} and failed_work["SAITS"]["type"] == "ValueError"
            assert "n_steps" in failed_work["SAITS"]["message"]
            metrics = json.loads(Path("run/Mean/metrics.json").read_bytes())
            assert json.loads(Path("run/results.json").read_bytes()) == {
                "task": "imputation",
                "results": {"Mean": metrics},
            }
            assert {r["metric"]: r["value"] for r in candidates[1]["metrics"]["scores"]} == metrics
            with h5py.File("run/Mean/predictions.h5") as result, h5py.File("test.h5") as source:
                assert result.attrs["input_sha256"] == hashlib.sha256(Path("test.h5").read_bytes()).hexdigest()
                actual = result["imputation"][:]
                mask = np.isnan(source["X"][:])
                assert mask.any() and np.isfinite(actual).all()
                assert np.mean(abs(actual[mask] - source["X_ori"][:][mask])) == pytest.approx(metrics["mae"])

            assert doc["diagnostics"][0]["severity"] == "warning"
        if case == "neural":
            assert [r["model"] for r in files if r["role"] == "model"] == ["SAITS"]
            assert paths[-2:] == [Path("run/failures.json"), Path("run/results.json")]


def interrupt_writer(case, patch):
    if case == "bad-h5-write":
        original = h5py.Group.create_dataset

        def dataset(group, *args, **kwargs):
            result = original(group, *args, **kwargs)
            if group.file.filename == "out.h5":
                raise OSError("interrupted H5")
            return result

        patch.setattr(h5py.Group, "create_dataset", dataset)
    else:
        original = json.dump

        def dump(data, stream, **kwargs):
            if getattr(stream, "name", None) == "scores.json":
                stream.write("{")
                raise OSError("interrupted JSON")
            return original(data, stream, **kwargs)

        patch.setattr(json, "dump", dump)


@pytest.mark.parametrize("transport", ["in-process", "subprocess", "compact"])
@pytest.mark.parametrize("case", CASES)
def test_training_payload(tmp_path, monkeypatch, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    _fixture(case)
    if transport == "compact":
        monkeypatch.setattr(core, "render", partial(core.render, bound=128))
    setup = ""
    if case in ("bad-h5-write", "bad-json-write"):
        interrupt_writer(case, monkeypatch)
        setup = (
            "import pytest; from tests.cli.test_training_payloads import interrupt_writer; "
            f"interrupt_writer({case!r},pytest.MonkeyPatch()); "
        )
    with witness(case, transport):
        doc = run_payload([*CASES[case].split(), "--json"], transport, setup)
    _check(case, doc)
    if case in GOLDENS:
        golden = Path(__file__).with_name("golden") / f"training-{case}.json"
        from golden_index import assert_golden

        assert_golden(golden, doc)


@pytest.mark.parametrize("root", [True, False])
def test_duplicate_before_execution(tmp_path, monkeypatch, root):
    monkeypatch.chdir(tmp_path)
    _fixture("bad-duplicate")
    for mode in ([], ["--json"]):
        args = (ROOT if root else CASES["bad-duplicate"]).split()
        reply = CliRunner().invoke(cli, [*args, *mode])
        assert reply.exit_code == 1 and "unique" in reply.output
        assert not Path("run").exists() and not Path("training.log").exists()


@pytest.mark.parametrize(
    "case,field",
    [
        ("bad-train", "seed"),
        ("scaled", "scaler_state.mean"),
        ("classes", "classification_proba"),
        ("summary", "model.restoration.reason"),
        ("study", "search_space.d_model.choices"),
        ("neural", "models[1].params.epochs"),
    ],
)
def test_invalid_record(tmp_path, monkeypatch, case, field):
    monkeypatch.chdir(tmp_path)
    _fixture(case)
    if case == "summary":
        from pypots.utils.checkpoint import load_checkpoint, save_checkpoint

        checkpoint = load_checkpoint("model.pypots")
        checkpoint["metadata"]["model"]["restoration"]["reason"] = 123
        save_checkpoint("model.pypots", checkpoint, overwrite=True)
    if case == "scaled":
        from ai4ts.data_protocols.preparation.scaling import state_sha256

        with h5py.File("test.h5", "a") as f:
            state = json.loads(f.attrs["scaler_state"])
            state["mean"][0] = True
            binding = json.loads(f.attrs["pypots_binding"])
            binding["scaler_sha256"] = state_sha256(state)
            f.attrs["pypots_binding"] = core.encode(binding)
            f.attrs["scaler_state"] = core.encode(state)
    if case == "classes":
        _h5("pred.h5", classification_proba=np.array([b".1", b".6", b".9", b".7"]))
    cfg = json.loads(Path("config.json").read_text())
    if case == "study":
        cfg["search_space"]["d_model"]["choices"] = [{}]
    if case == "neural":
        cfg["models"][1]["params"]["epochs"] = True
    Path("config.json").write_text(core.encode(cfg))
    for mode in ([], ["--json"]):
        result = CliRunner().invoke(cli, [*CASES[case].split(), *mode])
        assert result.exit_code == 1 and field in result.output, (result.output, result.exception)
        if mode:
            doc = json.loads(result.stdout)
            assert doc["diagnostics"][0]["reason"] and not doc["data"]
    assert not Path("scores.json").exists() and not Path("run").exists()


@pytest.mark.parametrize("replace", [True, False])
def test_interrupted_output(tmp_path, monkeypatch, replace):
    monkeypatch.chdir(tmp_path)
    _fixture("imputation")
    target = Path("scores.json")
    target.write_text("old")

    def fail(data, stream, **kwargs):
        stream.write("partial")
        if replace:
            other = Path("other")
            other.write_text("foreign")
            replace_output(monkeypatch, other, target)
        raise OSError("interrupted")

    monkeypatch.setattr(json, "dump", fail)
    doc = run_payload([*CASES["imputation"].split(), "--json"], "in-process")
    assert doc["status"] == "error"
    if replace:
        assert doc["data"] == {} and target.read_text() == "foreign"
    else:
        (row,) = doc["data"]["artifacts"]
        assert row["role"] == "metrics" and row["access"] == "left" and not row["usable"]
        assert target.read_text() == "partial"


def test_mixed_partial_files(tmp_path, monkeypatch):
    from pypots.cli.workflows import benchmarking

    monkeypatch.chdir(tmp_path)
    _fixture("neural")
    save = benchmarking.predictions

    def fail(*args, **kwargs):
        save(*args, **kwargs)
        if kwargs["model"] == "Mean":
            raise OSError("interrupted")

    monkeypatch.setattr(benchmarking, "predictions", fail)
    doc = run_payload([*ROOT.split(), "--json"], "in-process")
    assert doc["status"] == "ok" and doc["data"]["candidates"][0]["status"] == "failed"
    rows = [r for r in doc["data"]["artifacts"] if r.get("model") == "Mean"]
    assert [r["role"] for r in rows] == ["config", "predictions"]
    assert all(r["access"] == "left" and not r["usable"] for r in rows)


def test_writer_events(tmp_path, monkeypatch):
    from pypots import base
    from pypots.imputation import SAITS

    monkeypatch.chdir(tmp_path)
    _fixture("save")
    Path("existing.pypots").write_text("old")

    def save(self, **kwargs):
        self.save("existing")
        self.save("same")
        self.save("same", overwrite=True)
        self.save("another")
        monkeypatch.setattr(base, "ddp_is_initialized", lambda: True)
        monkeypatch.setattr(base, "ddp_rank", lambda: 1)
        self._auto_save_model_if_necessary(saving_name="skip")

    monkeypatch.setattr(SAITS, "fit", save)
    doc = run_payload([*CASES["save"].split(), "--json"], "in-process")
    assert doc["status"] == "ok", doc
    assert [r["path"]["path"] for r in doc["data"]["artifacts"] if r["role"] == "model"] == [
        "same.pypots",
        "another.pypots",
    ]
    assert Path("existing.pypots").read_text() == "old" and not list(Path("fit").glob("*/skip.pypots"))


def test_pruned_literal_and_empty_geometry(monkeypatch):
    from pypots.cli import training_payloads
    from pypots.cli.workflows.evaluation.clustering import evaluate_clustering
    from pypots.hpo import HPOResult, HPOTrial

    trial = HPOTrial(3, "PRUNED", None, {"001": "01"}, None)
    best = HPOTrial(5, "COMPLETE", 0.2, {"001": False}, 0.4)
    result = HPOResult(5, best.params, best.metric, [trial, best], None, False)
    data = {}
    monkeypatch.setattr(training_payloads, "publish", data.update)
    training_payloads.study(result, {"search_space": {"001": {"type": "categorical"}}}, "imputation", "SAITS")
    assert [t["params"][0]["value_json"] for t in data["trials"]] == ['"01"', "false"]
    assert data["trials"][0]["duration_seconds"] is None and data["best_trial_number"] == 5
    assert training_payloads.scoring({}) == ({"scores": []}, {})
    results = evaluate_clustering(
        {"clustering": [0, 0, 1, 1], "z": [[0], [1], [4], [5]]}, {}, ["chs", "silhouette", "dbs"]
    )
    metrics, _ = training_payloads.scoring(results)
    assert metrics["internal_geometry"] == "z"
    assert [row["metric"] for row in metrics["scores"]] == [k for k in results if k in ("chs", "silhouette", "dbs")]


@pytest.mark.parametrize("options", ["--return-scores", "--threshold 0", "--threshold 0 --return-scores"])
def test_saved_detector_prediction(tmp_path, monkeypatch, options):
    from pypots.anomaly_detection import SAITS

    monkeypatch.chdir(tmp_path)
    x = np.ones((2, 4, 2), dtype=np.float32)
    x[:, 1] = np.nan
    _h5("test.h5", X=x)
    cfg = dict(MODEL, anomaly_rate=0.1)
    SAITS(**cfg, **FIT, device="cpu").save("model.pypots")
    if options == "--threshold 0":
        Path("config.json").write_text(core.encode({"task": "anomaly_detection", "model": dict(cfg, name="SAITS")}))
        options += " --config config.json"
    args = [*PREDICT.split(), *options.split()]
    if options == "--return-scores":
        from golden_index import assert_golden

        doc = run_payload([*args, "--json"], "in-process")
        assert_golden(Path(__file__).with_name("golden") / "training-detector.json", doc)
    run_payload([*args, "--output", "out.h5", "--json"], "in-process")
    with h5py.File("out.h5") as out:
        assert np.isnan(out["anomaly_score"][:, 1]).all()
        assert not out["anomaly_valid_mask"][:, 1].any()
        assert ("anomaly_detection" in out) == ("--threshold" in options)
        if "--threshold" in options:
            np.testing.assert_array_equal(
                out["anomaly_detection"][:],
                np.where(np.isnan(out["anomaly_score"][:]), -1, out["anomaly_score"][:] > 0),
            )


@pytest.mark.parametrize(
    ("options", "variant"),
    [
        ("", "choose"),
        ("--threshold nan", "finite"),
        ("--threshold inf", "finite"),
        ("--threshold -1", "finite"),
        ("--return-scores", "remove"),
        ("--threshold 1", "remove"),
    ],
)
def test_prediction_options(tmp_path, monkeypatch, options, variant):
    from pypots.anomaly_detection import SAITS
    from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced

    monkeypatch.chdir(tmp_path)
    if variant == "remove":
        _fixture("predict")
    else:
        _h5("test.h5", X=np.ones((2, 4, 2), dtype=np.float32))
        SAITS(**MODEL, **FIT, anomaly_rate=0.1, device="cpu").save("model.pypots")
    args = [*PREDICT.split(), *options.split(), "--output", "out.h5"]
    result = CliRunner().invoke(cli, [*args, "--json"])
    assert result.exit_code == 2, (result.output, result.exception)
    doc = json.loads(result.stdout)
    assert_produced(doc, REGISTRY, "PREDICTION_OPTIONS_INVALID", variant)
    if not options:
        human = CliRunner().invoke(cli, args)
        assert human.exit_code == 2 and "--threshold" in human.output and "--return-scores" in human.output
    assert not Path("out.h5").exists()
