"""Real Q2 producer witnesses for supplied files, evaluation boundaries and metadata."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from ai4ts.data_protocols.preparation.registry import WindowEntry, WindowRegistry
from ai4ts.evaluation.positions import build_registry_positions
from click.testing import CliRunner
from safetensors.torch import save_file

from pypots.cli.pypots_cli import cli
from pypots.forecasting.backtest.baselines import baseline_predictions
from pypots.utils.artifact import FORMAT_ID, new_metadata, validate_metadata
from pypots.utils.probe import fit_linear_probe
from pypots.utils.tsa_cli_core import from_error
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced


def witness(call, reason, variant, details=None, exception=ValueError):
    with pytest.raises(exception) as caught:
        call()
    return assert_produced(from_error(caught.value, "pypots-cli"), REGISTRY, reason, variant, details=details)


def test_registry_decoder_cross_tool(tmp_path):
    import ai4ts.refusals
    from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
    from ai4ts.tsa_cli_core import load_registry

    source = tmp_path / "source.csv"
    source.write_text("entity,x\na,1\na,2\na,3\na,4\n")
    prepared = prepare_for_pypots(
        source, task="imputation", window_size=2, schema_mapping={"sample_id_col": "entity", "feature_cols": ["x"]}
    )
    registry = prepared["registry"]
    path = tmp_path / "recorded.json"
    registry.to_json(path)
    document = json.loads(path.read_text())
    document["format_version"] = 999
    path.write_text(json.dumps(document))
    supplied = tmp_path / "supplied.json"
    supplied.write_bytes(path.read_bytes())
    prediction = tmp_path / "prediction.h5"
    with h5py.File(prediction, "w") as handle:
        handle["X"] = prepared["X"]
    before = {p: p.read_bytes() for p in (path, supplied, prediction, source)}
    ai_registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    for p in (path, supplied):
        output = tmp_path / "out.csv"
        args = ["data", "reconstruct", "--predictions", str(prediction), "--registry", str(p), "--output", str(output)]
        for machine in (False, True):
            result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
            assert result.exit_code == 1, (result.output, result.exception)
            if machine:
                assert_produced(
                    json.loads(result.stdout),
                    ai_registry,
                    "DECLARATION_INVALID",
                    "recover",
                    details={"field": "registry", "check": "format_version"},
                    wrapped=True,
                )
        assert not output.exists()
    assert before == {p: p.read_bytes() for p in before}


def baseline_refusal(fault):
    raw = pd.DataFrame({"entity": ["a"] * 5, "x": [np.nan, np.nan, np.nan, 1.0, 2.0]})
    entry = WindowEntry(0, "a", 1, 3, row_indices=[1, 2], target_row_indices=[3, 4], forecast_origin=2)
    reg = WindowRegistry(
        entries=[entry],
        column_roles={"sample_id_col": "entity", "timestamp_col": None},
        target_features=["x"],
        n_pred_steps=2,
    )
    pos = build_registry_positions(raw, reg)
    if fault == "isolation":
        entry.forecast_origin = 1
        return witness(
            lambda: baseline_predictions(raw, pos, [0, 1], 2),
            "SPLIT_POLICY_UNSUPPORTED",
            "choice",
            {"operation": "forecast_baselines", "boundary": "history_origin"},
        )
    return witness(
        lambda: baseline_predictions(raw, pos, [0, 1], 2), "SPLIT_SUPPORT_TOO_SHORT", "choice", {"unit": "observations"}
    )


def test_baseline_isolation_and_support():
    for fault in ("isolation", "support"):
        entry = baseline_refusal(fault)
        assert entry["category"] == "INPUT" and entry["requires_approval"] is True


def test_linear_probe_pair_refusals():
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.tile([0, 1], 4)
    witness(
        lambda: fit_linear_probe(X, y),
        "CONFIGURATION_INVALID",
        "correct",
        {"field": "validation", "check": "selection_pair"},
    )
    witness(
        lambda: fit_linear_probe(X, y, cv=2, X_test=X),
        "EVALUATION_TRUTH_MISSING",
        "recover",
        {"field": "test_pair", "task": "representation"},
    )
    witness(
        lambda: fit_linear_probe(X, y, cv=2, C_grid=[0]),
        "CONFIGURATION_INVALID",
        "correct",
        {"field": "C_grid", "check": "positive_grid"},
    )
    witness(
        lambda: fit_linear_probe(X, y, cv=2, metric="invalid"),
        "CONFIGURATION_INVALID",
        "correct",
        {"field": "metric", "check": "selection_metric"},
    )


@pytest.mark.parametrize("fault", ["digest", "revision", "type", "integrity"])
def test_artifact_declaration_faults(tmp_path, fault):
    metadata = new_metadata()
    metadata["state"]["external_dependencies"] = [
        {"source": "local", "identifier": "weights", "files": [{"filename": "weights", "sha256": "a" * 64}]}
    ]
    if fault == "digest":
        metadata["state"]["external_dependencies"][0]["files"][0]["sha256"] = "invalid"
    elif fault == "revision":
        metadata["state"]["external_dependencies"][0]["revision"] = "invalid"
    elif fault == "type":
        metadata["state"]["external_dependencies"] = {}
    else:
        metadata["state"]["integrity"] = {"algorithm": "sha256", "scope": "tensor_payload", "digest": "bad"}
    witness(
        lambda: validate_metadata(metadata),
        "ARTIFACT_METADATA_INVALID",
        None,
        exception=TypeError if fault == "type" else ValueError,
    )
    path = tmp_path / "model.pypots"
    save_file({}, str(path), metadata={"format": FORMAT_ID, "metadata": json.dumps(metadata)})
    before = path.read_bytes()
    args = ["model", "inspect", "--path", str(path)]
    for machine in (False, True):
        result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
        assert result.exit_code == 1, (result.output, result.exception)
        if machine:
            assert_produced(json.loads(result.stdout), REGISTRY, "ARTIFACT_METADATA_INVALID", None)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("fault", ["incomplete", "missing"])
def test_h5_units_proof(tmp_path, bound, fault):
    from ai4ts.data_protocols.metadata.feature_semantics import prepare_feature_semantics
    from ai4ts.data_protocols.preparation.registry import WindowRegistry
    from ai4ts.data_protocols.preparation.scaling import state_sha256

    from pypots.data.saving.h5 import load_bound_h5
    from tests.cli.test_round7b_fingerprints import _cli_refusal, _prepared

    _, prepared = _prepared(tmp_path / "prepared")
    registry = WindowRegistry.from_json(prepared.with_name("train_registry.json"))
    path = prepared.with_name("units.h5")
    path.write_bytes(prepared.read_bytes())
    with h5py.File(path, "a") as handle:
        if fault == "incomplete":
            handle.attrs["feature_semantics"] = "null"
        else:
            state = json.loads(handle.attrs["task_state"])
            state["feature_semantics"] = prepare_feature_semantics(
                {"a": "m"}, state["roles"]["feature_cols"], state["training_source_sha256"]
            )
            state["feature_semantics_sha256"] = state_sha256(state["feature_semantics"])
            registry.task_state_sha256 = state_sha256(state)
            handle.attrs["task_state"] = json.dumps(state)
            handle.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
    if bound:
        registry.to_json(path.with_name("units_registry.json"))
    reason = "PREDICTION_BINDING_MISMATCH" if bound else "DATASET_INVALID"
    variant = "recover" if bound else "matching_dataset"
    details = {"field": "feature_semantics"} if bound else {"field": "feature_semantics", "check": "binding"}
    witness(lambda: load_bound_h5(path), reason, variant, details)
    result = _cli_refusal(["evaluate", "--task", "forecasting", "--predictions", prepared, "--ground_truth", path])
    assert_produced(result, REGISTRY, reason, variant, details=details)


@pytest.mark.parametrize(
    "contents,check",
    [
        (b"{", "decode"),
        (b"\xff", "decode"),
        (b"{}", "structure"),
        (b"[]", "structure"),
        (b'{"window_size": 2, "n_features": 1, "entries": [{"unknown": 1}]}', "structure"),
    ],
)
def test_malformed_registry_cross_tool(tmp_path, contents, check):
    import ai4ts.refusals
    from ai4ts.tsa_cli_core import load_registry

    path = tmp_path / "registry.json"
    path.write_bytes(contents)
    prediction = tmp_path / "prediction.h5"
    with h5py.File(prediction, "w") as handle:
        handle["X"] = np.ones((1, 2, 1))
    output = tmp_path / "out.csv"
    registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    args = ["data", "reconstruct", "--predictions", str(prediction), "--registry", str(path), "--output", str(output)]
    for machine in (False, True):
        result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
        assert result.exit_code == 1, (result.output, result.exception)
        if machine:
            entry = assert_produced(
                json.loads(result.stdout),
                registry,
                "DECLARATION_INVALID",
                "recover",
                details={"field": "registry", "check": check},
                wrapped=True,
            )
            assert entry["category"] == "INPUT"
    assert path.read_bytes() == contents and not output.exists()


@pytest.mark.parametrize("window_id", [1, 0, -1, 2, 10**100])
def test_reconstruct_requires_each_prediction_window_once(tmp_path, window_id):
    """A registry whose window ids do not number the prediction windows 0..n-1 is refused, never misindexed."""
    import ai4ts.refusals
    from ai4ts.tsa_cli_core import load_registry

    entries = [
        {"window_id": 0, "original_sample_id": "a", "start_step": 0, "end_step": 2},
        {"window_id": window_id, "original_sample_id": "a", "start_step": 2, "end_step": 4},
    ]
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"window_size": 2, "n_features": 1, "entries": entries}))
    prediction = tmp_path / "prediction.h5"
    with h5py.File(prediction, "w") as handle:
        handle["X"] = np.arange(4.0).reshape(2, 2, 1)
    registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    for machine in (False, True):
        output = tmp_path / f"out-{machine}.csv"
        args = [
            "data",
            "reconstruct",
            "--predictions",
            str(prediction),
            "--registry",
            str(path),
            "--output",
            str(output),
        ]
        result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
        if window_id == 1:
            assert result.exit_code == 0, (result.output, result.exception)
            assert pd.read_csv(output)["feat_0"].tolist() == [0.0, 1.0, 2.0, 3.0]
            continue
        assert result.exit_code == 1, (result.output, result.exception)
        assert not output.exists()
        if machine:
            details = {"field": "registry", "check": "structure"}
            assert_produced(
                json.loads(result.stdout), registry, "DECLARATION_INVALID", "recover", details=details, wrapped=True
            )


@pytest.mark.parametrize(
    "case,check",
    [
        ("valid", None),
        ("span_shorter_than_rows", "window_coverage"),
        ("moved_to_other_sample", "window_coverage"),
        ("gap", "window_coverage"),
        ("mixed_id_types", "structure"),
        ("null_id", "structure"),
        ("empty", "window_coverage"),
    ],
)
def test_reconstruct_refuses_contradictory_coverage(tmp_path, case, check):
    """Array reconstruction refuses a registry whose spans, rows or sample IDs contradict each other."""
    import ai4ts.refusals
    from ai4ts.tsa_cli_core import load_registry

    entries = [
        {"window_id": i, "original_sample_id": sid, "start_step": start, "end_step": start + 2}
        for i, (sid, start) in enumerate([("a", 0), ("a", 2), ("b", 0), ("b", 2)])
    ]
    for i, entry in enumerate(entries):
        entry["row_indices"] = [2 * i, 2 * i + 1]
    if case == "span_shorter_than_rows":
        entries[1]["end_step"] = 3
    elif case == "moved_to_other_sample":
        entries[1]["original_sample_id"] = "b"
    elif case == "gap":
        entries[1].update(start_step=3, end_step=5, row_indices=[3, 4])
    elif case == "mixed_id_types":
        entries[2]["original_sample_id"] = entries[3]["original_sample_id"] = 7
    elif case == "null_id":
        entries[3]["original_sample_id"] = None
    elif case == "empty":
        entries = []
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"window_size": 2, "n_features": 1, "task_type": "imputation", "entries": entries}))
    prediction = tmp_path / "prediction.h5"
    with h5py.File(prediction, "w") as handle:
        handle["X"] = np.arange(2.0 * len(entries)).reshape(len(entries), 2, 1)
    registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    for machine in (False, True):
        output = tmp_path / f"out-{machine}.csv"
        args = [
            "data",
            "reconstruct",
            "--predictions",
            str(prediction),
            "--registry",
            str(path),
            "--output",
            str(output),
        ]
        result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
        if check is None:
            assert result.exit_code == 0, (result.output, result.exception)
            assert pd.read_csv(output)["feat_0"].tolist() == [float(i) for i in range(8)]
            continue
        assert result.exit_code == 1, (result.output, result.exception)
        assert not output.exists()
        if machine:
            details = {"field": "registry", "check": check}
            assert_produced(
                json.loads(result.stdout), registry, "DECLARATION_INVALID", "recover", details=details, wrapped=True
            )


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize(
    "fault,field,resealed",
    [
        ("encoding", "task_state", False),
        ("encoding", "task_state", True),
        ("structure", "task_state", True),
        ("scaler", "scaler", False),
        ("scaler", "scaler", True),
        ("malformed", "task_state", False),
        ("binding", "binding", False),
    ],
)
def test_bound_component_validation(tmp_path, bound, fault, field, resealed, monkeypatch):
    import ai4ts.refusals
    from ai4ts.data_protocols.preparation.scaling import state_sha256
    from ai4ts.tsa_cli_core import load_registry

    from pypots.data.saving import h5
    from tests.cli.test_round7b_fingerprints import _cli_refusal, _prepared

    _, path = _prepared(tmp_path / "prepared")
    registry_path = path.with_name("train_registry.json")
    registry = WindowRegistry.from_json(registry_path)
    with h5py.File(path, "a") as handle:
        state = json.loads(handle.attrs["task_state"])
        if fault in ("encoding", "structure"):
            if fault == "encoding":
                state["categorical_encoding"] = {"invalid": {}}
            else:
                state["roles"] = []
            handle.attrs["task_state"] = json.dumps(state)
            if resealed:
                registry.task_state_sha256 = state_sha256(state)
                handle.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
        elif fault == "scaler":
            scaler = json.loads(handle.attrs["scaler_state"])
            scaler["scale"][0] = 0
            handle.attrs["scaler_state"] = json.dumps(scaler)
            if resealed:
                # The separately bound scaler has a matching digest but malformed values.
                registry.scaler_sha256 = state_sha256(scaler)
                handle.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
        elif fault == "malformed":
            handle.attrs["task_state"] = "{"
        else:
            handle.attrs["pypots_binding"] = "{"
    if bound:
        registry.to_json(registry_path)
    else:
        registry_path.unlink()
    proof = bound and fault != "binding"
    calls = []
    original = h5._recorded_registry

    def observe(handle, data_path):
        calls.append(data_path)
        return original(handle, data_path)

    monkeypatch.setattr(h5, "_recorded_registry", observe)
    ai_registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    ai_details = {
        "encoding": {"field": "forecast_encoding", "check": "encoding_targets"},
        "structure": {"field": "task_state", "check": "structure"},
    }.get(fault, {"field": "scaler", "check": "parameter_range"})

    def assert_refusal(response):
        if proof:
            entry = assert_produced(
                response, REGISTRY, "PREDICTION_BINDING_MISMATCH", "recover", details={"field": field}
            )
            assert entry["category"] == "STATE"
            if resealed:
                assert_produced(entry["cause"], ai_registry, "DECLARATION_INVALID", "recover", details=ai_details)
            else:
                assert "cause" not in entry
        elif resealed:
            assert_produced(response, ai_registry, "DECLARATION_INVALID", "recover", details=ai_details, wrapped=True)
        else:
            assert_produced(
                response,
                REGISTRY,
                "DATASET_INVALID",
                "matching_dataset",
                details={"field": field, "check": "binding"},
            )

    before = path.read_bytes()
    with pytest.raises(ValueError) as caught:
        h5.load_bound_h5(path)
    assert calls == [path]
    assert_refusal(from_error(caught.value, "pypots-cli"))
    assert_refusal(_cli_refusal(["evaluate", "--task", "forecasting", "--predictions", path, "--ground_truth", path]))
    # predict checks the binding before loading a model, with and without --output.
    output = tmp_path / "predictions.h5"
    for args in ([], ["--output", output]):
        assert_refusal(_cli_refusal(["predict", "--model_path", path, "--test_set", path, *args]))
        assert not output.exists()
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "fault,details",
    [
        ("roles", {"field": "task_state", "check": "structure"}),
        ("no_preprocessing", {"field": "task_state", "check": "structure"}),
        ("raw_state", {"field": "task_state", "check": "preprocessing"}),
        ("root_number", {"field": "object"}),
        ("root_true", {"field": "object"}),
        ("root_null", {"field": "object"}),
        ("root_list", {"field": "object"}),
        ("scaler_overflow", {"field": "scaler", "check": "parameter"}),
        ("standalone_scaler_overflow", {"field": "scaler", "check": "parameter"}),
        ("standalone_scaler_nan", {"field": "scaler", "check": "parameter"}),
        ("standalone_scaler_undecodable", {"field": "scaler", "check": "decode"}),
    ],
)
def test_supplied_task_state_refusals(tmp_path, fault, details):
    """A user-named task state is input: malformed or disagreeing with the options, never INTERNAL or STATE."""
    import ai4ts.refusals
    from ai4ts.tsa_cli_core import load_registry

    from tests.cli.test_round7b_fingerprints import _prepared

    source, path = _prepared(tmp_path / "prepared")
    with h5py.File(path) as handle:
        state = json.loads(handle.attrs["task_state"])
    if fault == "roles":
        state["roles"] = []
    elif fault == "no_preprocessing":
        del state["preprocessing"]
    elif fault == "raw_state":
        state.update(preprocessing=None, scaler_state=None)
    elif fault == "scaler_overflow":
        # Valid JSON: an integer that no float can hold, as the second mean.
        state["scaler_state"]["mean"][1] = 10**400
    # A standalone --scaler next to the unchanged state; Python's JSON writer emits NaN, as a user's tool might.
    scaler = {"mean": [0, 10**400]} if fault == "standalone_scaler_overflow" else {"extra": float("nan")}
    scaler_args = []
    if fault.startswith("standalone_scaler"):
        scaler_path = tmp_path / "scaler.json"
        undecodable = fault == "standalone_scaler_undecodable"
        scaler_path.write_text("{" if undecodable else json.dumps({**state["scaler_state"], **scaler}))
        scaler_args = ["--scaler", str(scaler_path)]
    supplied = tmp_path / "state.json"
    roots = {"root_number": "42", "root_true": "true", "root_null": "null", "root_list": "[]"}
    supplied.write_text(roots.get(fault) or json.dumps(state))
    ai_registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    for mode in ([], ["--json"]):
        output = tmp_path / f"test-{bool(mode)}.h5"
        args = ["data", "prepare", "--input", str(source), "--output", str(output), "--task", "forecasting"]
        args += ["--set_type", "test", "--task_state", str(supplied), "--preprocessing", "standard-v1", *mode]
        args += scaler_args
        reply = CliRunner().invoke(cli, args)
        assert reply.exit_code == 1, (reply.output, reply.exception)
        assert not output.exists()
        if mode:
            response = json.loads(reply.stdout)
            assert response["diagnostics"][0]["category"] == "INPUT"
            assert_produced(response, ai_registry, "DECLARATION_INVALID", "recover", details=details, wrapped=True)


@pytest.mark.parametrize("fault", ["format", "empty", "misaligned", "denied", "missing", "array"])
def test_generic_h5_reader_refusals(tmp_path, monkeypatch, fault):
    from pypots.data.dataset.base import BaseDataset

    path = tmp_path / "supplied.h5"
    data = str(path)
    if fault == "format":
        path.write_bytes(b"not HDF5")
    elif fault == "array":
        data = {"X": np.empty((0, 2, 1))}
    elif fault != "missing":
        with h5py.File(path, "w") as handle:
            handle["X"] = np.zeros((0 if fault == "empty" else 2, 2, 1))
            handle["X_pred"] = np.zeros((1, 1, 1))
    if fault == "denied":

        def denied(*args, **kwargs):
            raise PermissionError(13, "Permission denied", str(path))

        monkeypatch.setattr(h5py, "File", denied)
    exception = TypeError if fault in ("format", "denied") else FileNotFoundError if fault == "missing" else ValueError
    with pytest.raises(exception) as caught:
        BaseDataset(data, False, fault == "misaligned", False)
    diagnostic = from_error(caught.value, "pypots-cli")
    if fault in ("denied", "missing"):
        assert_produced(diagnostic, REGISTRY, "FILE_INACCESSIBLE", "restore_access", details={"path": path.name})
    else:
        assert_produced(
            diagnostic,
            REGISTRY,
            "DATASET_INVALID",
            "matching_dataset",
            details={"check": "format" if fault == "format" else "window_count"},
        )


@pytest.mark.parametrize(
    "payload,second,field,check,exception",
    [
        ('{"task": "imputation"}', False, "override", "task_mapping", ValueError),
        ('{"model": {"name": "SAITS"}}', False, "model", "name", ValueError),
        ('{"training": []}', False, "training", "mapping", TypeError),
        ("{}", True, "override", "duplicate", ValueError),
    ],
)
def test_candidate_override_content(tmp_path, payload, second, field, check, exception):
    from pypots.forecasting.backtest.configuration import _candidate_config

    override = tmp_path / "DLinear.json"
    override.write_text(payload)
    overrides = [override]
    if second:
        other = tmp_path / "DLinear.yaml"
        other.write_text("{}")
        overrides.append(other)
    properties = {"full": {"n_samples": 8, "n_steps": 4, "n_features": 1, "n_pred_steps": 2, "n_pred_features": 1}}
    with pytest.raises(exception) as caught:
        _candidate_config("DLinear", "full", properties, overrides, "cpu")
    assert_produced(
        from_error(caught.value, "pypots-cli"),
        REGISTRY,
        "CONFIGURATION_INVALID",
        "correct",
        details={"field": field, "check": check},
    )
    assert override.read_text() == payload
