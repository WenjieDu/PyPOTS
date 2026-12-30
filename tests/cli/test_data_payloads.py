"""Data command presentations and current-file evidence through the contract root."""

import errno
import hashlib
import json
import os
import pickle
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.data.saving.h5 import save_bound_predictions
from pypots.utils import tsa_cli_core as core
from tests.cli.payload_runner import replace_output, run_payload

PREPARE = "prepare --task imputation --window_size 4 --schema_mapping roles.json"
LOAD = "load --output_dir out --dataset"
EXPORT = "reconstruct --predictions pred.h5 --registry reg.json --output result.csv"
CASES = {
    "single": PREPARE + " --input values.csv --output x.h5 --output_dir ignored",
    "batch": PREPARE
    + " --train values.csv --val values.csv --output_dir out --preprocessing standard-v1 --feature_units units.json",
    "plan": "prepare --input values.csv --plan plan.json --set_type train --output x.h5",
    "bad-roles": PREPARE + " --input values.csv --output x.h5",
    "sidecar-left": PREPARE + " --input values.csv --output x.h5",
    "members": "describe --input x.h5",
    "empty": "describe --input x.h5",
    "undefined": "describe --input x.h5",
    "bad-h5": "describe --input x.h5",
    "union": "list",
    "bad-catalog": "list",
    "plain": LOAD + " ett_h1",
    "standard": LOAD + " beijing_air_quality --preprocessing standard-v1 --seed 11",
    "bad-processor": LOAD + " ett_h1",
    "load-left": LOAD + " ett_h1",
    "shuffle": "split --input x.h5 --output_dir out --seed 3",
    "bad-x": "split --input x.h5 --output_dir out",
    "split-left": "split --input x.h5 --output_dir out",
    "h5": "convert --input values.csv --output dir/../converted.h5",
    "npy": "convert --input values.pkl --output converted.NPY",
    "pkl": "convert --input values.csv --output converted.pkl",
    "bad-pickle": "convert --input values.pkl --output converted.pkl",
    "convert-left": "convert --input values.pkl --output converted.h5",
    "legacy": EXPORT,
    "explicit": EXPORT + " --key 001",
    "unique": EXPORT,
    "semantic": EXPORT + " --source_csv values.csv",
    "csv-left": EXPORT,
    "bad-key": EXPORT + " --key absent",
    "occupied": EXPORT + " --source_csv values.csv",
}
ERRORS = {name for name in CASES if name.startswith("bad-") or name.endswith("-left")} | {"occupied"}
GOLDENS = {"single", "members", "undefined", "plain", "shuffle", "npy", "semantic", "bad-x", "split-left"}


def _processor():
    return {"train_X": np.ones((3, 2, 1)), "val_X": np.ones((1, 2, 1))}


def _standard():
    from sklearn.preprocessing import StandardScaler

    x = np.arange(8.0).reshape(2, 2, 2)
    scaler = StandardScaler().fit(x.reshape(-1, 2))
    return {"train_X": x, "val_X": x, "test_X": x, "n_features": 2, "scaler": scaler}


def offline(case, patch):
    if case == "csv-left":
        import pandas as pd

        def interrupted(frame, stream, **options):
            stream.write(b"partial")
            raise OSError("interrupted CSV write")

        patch.setattr(pd.DataFrame, "to_csv", interrupted)
        return

    import tsdb
    from benchpots import datasets

    patch.setattr(tsdb, "list", lambda: ["001", "01", "001"] if case == "union" else [None])
    patch.setattr(
        datasets, "preprocess_ett", (lambda: {"train_X": np.array(1)}) if case == "bad-processor" else _processor
    )
    patch.setattr(datasets, "preprocess_beijing_air_quality", _standard)


def _fixtures(case, leaf):
    Path("values.csv").write_text("a,b\n" + "".join(f"{i},{2 * i}\n" for i in range(60)))
    Path("roles.json").write_text('{"feature_cols":["b","a"]}' if case != "bad-roles" else "[]")
    if case == "plan":
        from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan

        plan = create_ingestion_plan(
            Path("values.csv"),
            task="forecasting",
            roles={"feature_cols": ["a", "b"]},
            window_size=4,
            horizon=2,
            targets=["b", "a"],
            split_policy="chronological",
            rows_are_time=True,
        )
        assert plan["status"] == "ready"
        Path("plan.json").write_text(json.dumps(plan))
    if case == "batch":
        Path("units.json").write_text('{"a":"m","b":"s"}')
    if case == "sidecar-left":
        Path("x_registry.json").mkdir()
    if case in ("split-left", "load-left"):
        Path("out/val.h5").mkdir(parents=True)
        Path("out/test.h5").write_bytes(b"old")
    if leaf in ("describe", "split"):
        with h5py.File("x.h5", "w", track_order=True) as h:
            if case == "members":
                h["01"] = [1, 2]
                h["001"] = [3, 4]
                h["X"] = np.array([[1.0, np.nan], [3.0, 2.0]])
                h["metadata"] = 9
                h["nested/a"] = [1]
            if case == "undefined":
                h["X"] = np.array([np.nan])
                h["empty"] = np.array([], dtype=float)
                h["inf"] = np.array([1.0, np.inf])
                h["complex"] = np.array([1 + 2j])
            if leaf == "split":
                h["X"] = 1 if case == "bad-x" else np.arange(11).reshape(11, 1)
        if case == "bad-h5":
            Path("x.h5").write_bytes(b"bad")
    if leaf == "convert":
        Path("dir").mkdir()
        Path("values.pkl").write_bytes(pickle.dumps({"X": np.ones((2, 3))}))
        if case == "bad-pickle":
            Path("values.pkl").write_bytes(b"bad")
            Path("converted.pkl").write_bytes(b"old")
        if case == "convert-left":
            Path("values.pkl").write_bytes(pickle.dumps({"X": np.ones(2), "other": object()}))
    if leaf == "reconstruct":
        from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots

        result = prepare_for_pypots(
            "values.csv", task="imputation", window_size=4, schema_mapping={"feature_cols": ["a", "b"]}
        )
        registry = result["registry"]
        registry.to_json("reg.json")
        with h5py.File("base.h5", "w") as h:
            h.attrs["split_role"] = "train"
            h.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
        key = {"explicit": "001", "unique": "forecasting", "legacy": "X"}.get(case, "imputation")
        save_bound_predictions({key: result["X"]}, "pred.h5", "base.h5")
        if case == "occupied":
            Path("result.csv").write_bytes(b"old")


def _check_files(case, data):
    rows = data.get("artifacts", [])
    for row in rows:
        file = Path(row["path"]["path"])
        assert row["path"]["base"] == ("absolute" if file.is_absolute() else "cwd")
        assert file.is_file() and row["exists"] and row["usable"] == (row["access"] == "written")
        if "sha256" in row or "bytes" in row:
            raw = file.read_bytes()
            assert len(raw) == row["bytes"] and hashlib.sha256(raw).hexdigest() == row["sha256"]
        if "n_samples" in row:
            with h5py.File(file) as handle:
                assert row["n_samples"] == handle["X"].shape[0]
    if case.endswith("-left"):
        assert set(data) == {"artifacts"} and len(rows) == 1
        row = rows[0]
        assert row["access"] == "left" and "n_samples" not in row and row["role"] == "data"
        if case == "csv-left":
            assert row["path"]["path"] == "result.csv" and Path("result.csv").read_bytes() == b"partial"
        if case in ("split-left", "load-left"):
            assert row["split_role"] == "train" and row["path"]["path"] == str(Path("out/train.h5"))
            assert Path("out/test.h5").read_bytes() == b"old"
    elif case in ERRORS:
        assert data == {}
    else:
        assert all(row["access"] in ("read", "written") for row in rows)
    if case == "bad-pickle":
        assert Path("converted.pkl").read_bytes() == b"old"
    if case == "h5":
        assert rows[-1]["path"] == {"base": "absolute", "path": str(Path.cwd() / "converted.h5")}
    if case == "batch":
        assert [r["role"] for r in rows] == ["units", "schema_mapping"] + [
            "input",
            "data",
            "units",
            "scaler",
            "registry",
        ] * 2
        assert [r["split_role"] for r in rows[2:]] == ["train"] * 5 + ["val"] * 5
        assert [r["split_role"] for r in data["splits"]] == ["train", "val"]
        assert data["splits"][0]["feature_columns"] == ["b", "a"]
    if case == "plan":
        assert rows[0]["role"] == "plan" and "task_state" in [r["role"] for r in rows]
        assert data["task"] == "forecasting"
    if case == "standard":
        assert [r["role"] for r in rows] == ["scaler", "record", "data", "data", "data"]
        assert data["seed"] == 11
    if case in ("legacy", "explicit", "unique", "semantic"):
        assert (
            data["key"] == {"legacy": "X", "explicit": "001", "unique": "forecasting", "semantic": "imputation"}[case]
        )
        assert data["mode"] == ("source_csv" if case == "semantic" else "array")


@pytest.mark.parametrize("transport", ["in-process", "subprocess", "compact"])
@pytest.mark.parametrize("case", CASES)
def test_data_payload(tmp_path, monkeypatch, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    args = CASES[case].split()
    _fixtures(case, args[0])
    setup = ""
    if args[0] in ("list", "load") or case == "csv-left":
        offline(case, monkeypatch)
        setup = f"import pytest; from tests.cli.test_data_payloads import offline; offline({case!r}, pytest.MonkeyPatch()); "
    if transport == "compact":
        monkeypatch.setattr(core, "render", partial(core.render, bound=128))
    with witness(case, transport):
        doc = run_payload(["data", *args, "--json"], transport, setup)
    assert doc["status"] == ("error" if case in ERRORS else "ok"), doc
    data = doc["data"]
    assert "unstable" not in data
    _check_files(case, data)
    if case == "union":
        names = [row["dataset"] for row in data["datasets"]]
        assert names == sorted(set(names)) and names[:2] == ["001", "01"]
        assert not data["datasets"][0]["h5_loader"]
    if case == "empty":
        assert data["keys"] == [] and data["n_samples"] is None
    if case == "undefined":
        assert len(doc["diagnostics"]) == 15 and all(
            item["reason"] == "DATA_STATISTIC_INVALID" for item in doc["diagnostics"]
        )
        assert data["keys"][0] == {"key": "X", "dtype": "float64", "shape": [1], "missing_rate": 1}
        assert data["keys"][2]["min"] == 1 and "max" not in data["keys"][2]
    if case in GOLDENS:
        golden = Path(__file__).with_name("golden") / f"data-{case}.json"
        if case == "split-left":
            assert "val.h5" in doc["diagnostics"][0]["message"]
            doc["diagnostics"][0]["message"] = "<val.h5 write error>"
        from golden_index import assert_golden

        assert_golden(golden, doc)


def _no_links(*args):
    raise OSError(errno.EINVAL, "The parameter is incorrect")  # exFAT on Windows


class _ByDescriptor:
    st_ctime_ns = 0  # Windows gives another time by descriptor than by path since Python 3.12.

    def __init__(self, info):
        self._info = info

    def __getattr__(self, name):
        return getattr(self._info, name)


@pytest.fixture
def windows(monkeypatch):
    """Refuse to remove or replace a file that this process holds open, and answer `fstat`, as Windows does."""
    from pypots.cli import model_payloads
    from pypots.utils import checkpoint

    fstat = os.fstat
    monkeypatch.setattr(os, "fstat", lambda fd: _ByDescriptor(fstat(fd)))
    monkeypatch.setattr(model_payloads, "_WINDOWS", True)

    def strict(operation):
        def call(file, *args, **kwargs):
            info = os.stat(file)
            for fd in range(3, 256):
                try:
                    held = os.path.samestat(info, os.fstat(fd))
                except OSError:
                    continue
                if held:
                    raise PermissionError(errno.EACCES, "The file is used by another process", str(file))
            return operation(file, *args, **kwargs)

        return call

    for name in ("unlink", "replace"):
        monkeypatch.setattr(os, name, strict(getattr(os, name)))
    monkeypatch.setattr(checkpoint, "_WINDOWS", True)


@pytest.mark.parametrize("links", [True, False])
def test_windows_exports_a_table(tmp_path, monkeypatch, windows, links):
    monkeypatch.chdir(tmp_path)
    if not links:
        monkeypatch.setattr(os, "link", _no_links)
    _fixtures("semantic", "reconstruct")
    before = set(tmp_path.iterdir())
    doc = run_payload(["data", *CASES["semantic"].split(), "--json"], "in-process", "")
    assert doc["status"] == "ok", doc
    _check_files("semantic", doc["data"])
    assert {file.name for file in set(tmp_path.iterdir()) - before} == {"result.csv"}


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("overwrite", [True, False])
def test_windows_saves_and_records_a_model(tmp_path, monkeypatch, windows, overwrite, links):
    import torch

    from pypots.utils import checkpoint

    if not links:
        monkeypatch.setattr(os, "link", _no_links)
    path, recorded = tmp_path / "model.pypots", []
    token = checkpoint._saved.set(lambda file: recorded.append)
    try:
        checkpoint.save_checkpoint(path, {"model_state_dict": {"w": torch.ones(2)}}, overwrite=overwrite)
    finally:
        checkpoint._saved.reset(token)
    (info,) = recorded
    assert os.path.samestat(info, path.stat())
    assert list(tmp_path.iterdir()) == [path]


def test_controls(monkeypatch):
    monkeypatch.setattr(core, "project", lambda *a, **kw: pytest.fail("control was projected"))
    for leaf in {command.split()[0] for command in CASES.values()}:
        for option, code in (("--help", 0), ("--unknown", 2)):
            reply = CliRunner().invoke(cli, ["data", leaf, option, "--json"])
            doc = core.load_child(reply.stdout_bytes)
            assert reply.exit_code == code and "payloads" not in doc and doc["data"] == {}


def test_wide_members(tmp_path):
    file = tmp_path / "wide.h5"
    with h5py.File(file, "w", track_order=True) as h:
        for i in range(120):
            h[f"{i:03}"] = [i]
    reply = CliRunner().invoke(cli, ["data", "describe", "--input", str(file), "--json"])
    stdout = json.loads(reply.stdout)
    assert not stdout["complete"] and stdout["data"] == {} and stdout["payloads"] == 1
    data = core.load_child(reply.stdout_bytes)["data"]
    assert data["artifacts"][0]["path"] == {"path": str(file), "base": "absolute"}
    assert [item["key"] for item in data["keys"]] == [f"{i:03}" for i in range(120)]


@pytest.mark.parametrize(
    "field",
    [
        "task_type",
        "strategy",
        "format_version",
        "source_row_count",
        "split_info",
        "imputation",
        "pypots_binding",
        "scaler_state.mean",
    ],
)
def test_bad_records(tmp_path, monkeypatch, field):
    monkeypatch.chdir(tmp_path)
    _fixtures("semantic", "reconstruct")
    reg = Path("reg.json")
    record = json.loads(reg.read_text())
    with h5py.File("pred.h5", "r+") as handle:
        if field == "imputation":
            del handle[field]
            handle.create_group(field)
        elif field == "pypots_binding":
            handle.attrs[field] = "[]"
        elif field == "scaler_state.mean":
            from ai4ts.data_protocols.preparation.registry import WindowRegistry
            from ai4ts.data_protocols.preparation.scaling import fit_scaler, state_sha256

            state = fit_scaler(np.arange(8.0).reshape(4, 2), ["a", "b"])
            state["mean"][0] = True
            record.update(preprocessing="standard-v1", scaler_sha256=state_sha256(state))
            reg.write_text(json.dumps(record))
            handle.attrs["pypots_binding"] = json.dumps(WindowRegistry.from_json(reg).prediction_binding())
            handle.attrs["scaler_state"] = json.dumps(state)
        else:
            record[field] = True
            reg.write_text(json.dumps(record))
    args = ["data", *CASES["semantic"].split()]
    human = CliRunner().invoke(cli, args)
    assert human.exit_code == 1 and field in human.output, (human.output, human.exception)
    doc = run_payload([*args, "--json"], "in-process")
    assert doc["status"] == "error" and not doc["data"] and not Path("result.csv").exists()
    assert doc["diagnostics"][0]["reason"] == "DATASET_INVALID"
    assert doc["diagnostics"][0]["details"]["field"].endswith(field)


@pytest.mark.parametrize("replace", [False, True])
def test_pickle_failure(tmp_path, monkeypatch, replace):
    monkeypatch.chdir(tmp_path)
    Path("in.csv").write_text("x\n1\n")
    target = Path("out.pkl")
    target.write_bytes(b"old")

    def fail(data, stream, protocol):
        stream.write(b"partial")
        if replace:
            Path("new").write_bytes(b"other")
            replace_output(monkeypatch, Path("new"), target)
        raise OSError("interrupted")

    monkeypatch.setattr(pickle, "dump", fail)
    args = ["data", "convert", "--input", "in.csv", "--output", str(target)]
    doc = run_payload([*args, "--json"], "in-process")
    assert doc["status"] == "error" and "pickle" in doc["diagnostics"][0]["message"]
    if replace:
        assert doc["data"] == {} and target.read_bytes() == b"other"
    else:
        (row,) = doc["data"]["artifacts"]
        assert row["access"] == "left" and not row["usable"] and target.read_bytes() == b"partial"
    assert CliRunner().invoke(cli, args).exit_code == 0


@pytest.mark.parametrize("name, content", [("x.csv", b"a\n\xe9\n"), ("x.npy", b""), ("x.npz", b"PK\x03\x04")])
def test_convert_refuses_a_file_that_cannot_be_read(tmp_path, name, content):
    source = tmp_path / name
    source.write_bytes(content)
    doc = run_payload(
        ["data", "convert", "--input", str(source), "--output", str(tmp_path / "x.h5"), "--json"], "in-process"
    )
    assert doc["diagnostics"][0]["reason"] == "DATASET_INVALID", doc


def test_replaced_before_append(tmp_path, monkeypatch):
    from pypots.cli.workflows.data_operations import preparation

    monkeypatch.chdir(tmp_path)
    _fixtures("single", "prepare")
    save = preparation.save_h5

    def replace(*args, **kwargs):
        save(*args, **kwargs)
        with h5py.File("other.h5", "w") as h:
            h["X"] = [42]
        Path("other.h5").replace("x.h5")

    monkeypatch.setattr(preparation, "save_h5", replace)
    doc = run_payload(["data", *CASES["single"].split(), "--json"], "in-process")
    assert doc["status"] == "error" and doc["data"] == {}
    with h5py.File("x.h5") as h:
        assert not h.attrs and h["X"][0] == 42


def test_load_outputs_removed_before_finalization(tmp_path, monkeypatch):
    from pypots.cli.workflows.data_operations import benchmarks

    monkeypatch.chdir(tmp_path)
    offline("plain", monkeypatch)
    save = benchmarks.save_h5

    def remove(data, file, **kwargs):
        save(data, file, **kwargs)
        Path(file).unlink()

    monkeypatch.setattr(benchmarks, "save_h5", remove)
    doc = run_payload(["data", *CASES["plain"].split(), "--json"], "in-process")
    assert doc["status"] == "error" and doc["data"] == {}
    assert "File changed during processing" in doc["diagnostics"][0]["message"]


def test_h5_input_gone_before_read(tmp_path, monkeypatch):
    from pypots.cli import data_payloads

    monkeypatch.chdir(tmp_path)
    _fixtures("members", "describe")
    original = data_payloads.read

    def vanish(file, *args, **kwargs):
        Path(file).unlink()
        return original(file, *args, **kwargs)

    monkeypatch.setattr(data_payloads, "read", vanish)
    doc = run_payload(["data", *CASES["members"].split(), "--json"], "in-process")
    assert doc["status"] == "error" and doc["data"] == {}
    assert doc["diagnostics"][0]["reason"] == "FILE_INACCESSIBLE"


def test_repeated_input_does_not_replace_first_observation(tmp_path, monkeypatch):
    from pypots.cli.workflows.data_operations import preparation

    monkeypatch.chdir(tmp_path)
    _fixtures("batch", "prepare")
    prepare = preparation.prepare_with_pipeline

    def change_source(*args, **kwargs):
        result = prepare(*args, **kwargs)
        if result["set_type"] == "train":
            source = Path("values.csv")
            Path("next.csv").write_bytes(source.read_bytes())
            Path("next.csv").replace(source)
        return result

    monkeypatch.setattr(preparation, "prepare_with_pipeline", change_source)
    doc = run_payload(["data", *CASES["batch"].split(), "--json"], "in-process")
    assert doc["status"] == "error"
    assert all(row["access"] == "left" and not row["usable"] for row in doc["data"]["artifacts"])


def test_bad_declaration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _fixtures("bad-roles", "prepare")
    args = ["data", *CASES["bad-roles"].split()]
    human = CliRunner().invoke(cli, args)
    assert human.exit_code == 1 and "schema_mapping" in human.output
    doc = run_payload([*args, "--json"], "in-process")
    assert doc["diagnostics"][0]["cause"]["reason"] == "DECLARATION_INVALID"
    assert not doc["data"] and not Path("x.h5").exists()
