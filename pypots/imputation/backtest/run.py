"""Select point imputers and evaluate the frozen candidate set under a run lock."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from ai4ts.data_protocols.preprocessing import state_sha256, transform_values
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.evaluation.imputation import prepare_training, score
from ai4ts.evaluation.receipts import (
    IMPUTATION_TEST_ARTIFACTS,
    artifact_hashes,
    complete_test,
    read_json,
    read_receipts,
    read_run,
    write_bytes,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.tables import prediction_table, write_tables

from ...forecasting.backtest.artifacts import lock_run, progress, read_candidate, recorded_budget, run_lock, versions
from ...forecasting.backtest.attempts import scoring_attempt
from ...forecasting.backtest.candidates import forecasting_device
from .candidates import (
    BASELINES,
    IneligibleImputer,
    baseline_tables,
    build_model,
    candidate_config,
    model_class,
    window_table,
)
from .holdout import build_positions


@dataclass(frozen=True)
class FittedCandidate:
    """A raw-window predictor using training data and masked role observations."""

    predict: Callable
    metadata: dict


def _record(method, kind, **details):
    return {"method": method, "kind": kind, "source": "agentictsa" if kind == "fitted" else "pypots", **details}


def _evaluated(record, table, positions, scaler):
    return {**record, "status": "evaluated", "score": score(table, positions, scaler)}


def _measure_external(method, adapter, train, split, positions, scaler):
    started = monotonic()
    record = _record(method, "fitted", **adapter.metadata)
    table = prediction_table(positions, positions.from_windows(adapter.predict(train, split)))
    return _evaluated(record, table, positions, scaler) | {"elapsed_seconds": monotonic() - started}, table


def _train_one(name, folder, train, val, positions, scaler, state, seconds, used, *, resume):
    if resume and (folder / "result.json").is_file():
        record = read_candidate(folder)
        table = (
            prediction_table(positions, np.load(folder / "predictions.npy", allow_pickle=False))
            if record["status"] == "evaluated"
            else None
        )
        return record, table, used
    folder.mkdir(parents=True, exist_ok=True)
    settings = state["identity"]
    record = _record(name, "trained")
    table = None
    started = monotonic()
    try:
        cls = model_class(name)
        if seconds <= 0:
            record["status"] = "over_budget"
        else:
            config = candidate_config(name, cls, train["X"], state["configs"].get(name, {}), settings["max_epochs"])
            seed, device = settings["seed"], settings["device"]
            model = build_model(cls, config, device, seed, max(1, int(seconds)))
            model._epoch_callback = lambda epoch: progress(
                folder.parents[1], "epoch", name, epoch=epoch, budget_seconds_used=used + monotonic() - started
            )
            model.fit(train, val)
            table = window_table(model, val["X"], positions, scaler)
            record = _evaluated(record, table, positions, scaler)
            record.update(
                config=config,
                epochs=model._epochs_completed,
                best_epoch=model.best_epoch,
                n_parameters=sum(param.numel() for param in model.model.parameters()),
                budget_stopped=model.training_time_exceeded,
            )
            model.save(str(folder / "model.pypots"))
            with (folder / "predictions.npy").open("wb") as stream:
                np.save(stream, table.values, allow_pickle=False)
    except IneligibleImputer as error:
        record.update(status="ineligible", message=str(error))
    except Exception as error:  # noqa: BLE001 - one model failure must leave the other candidates usable
        record.pop("score", None)
        record.update(status="failed", message=f"{type(error).__name__}: {error}")
    if record["status"] != "evaluated":
        table = None
        for name_to_remove in ("model.pypots", "predictions.npy"):
            (folder / name_to_remove).unlink(missing_ok=True)
    record["elapsed_seconds"] = monotonic() - started
    used += record["elapsed_seconds"]
    progress(folder.parents[1], record["status"], name, budget_seconds_used=used)
    write_json(folder / "result.json", {**record, "artifact_hashes": artifact_hashes(folder, ("result.json",))})
    return record, table, used


def _rank(rows):
    return sorted(
        (row for row in rows if row["status"] == "evaluated"),
        key=lambda row: (row["score"]["pooled_standardized_mae"], row.get("n_parameters", 0), row["method"]),
    )


def select(
    source,
    plan_path,
    output,
    *,
    candidates=(),
    external=None,
    configs=None,
    holdout=None,
    max_epochs=20,
    budget_seconds=1800,
    device="cpu",
    seed=2024,
    resume=False,
    command=(),
):
    """Train each candidate on train and rank point predictions on the validation holdout."""
    source, plan_path, output = (Path(value).resolve() for value in (source, plan_path, output))
    plan = read_json(plan_path)
    external, configs = external or {}, configs or {}
    names = [*BASELINES, *candidates, *external]
    if len(names) != len(set(names)):
        raise ValueError("Candidate names must be distinct from each other and the required baselines.")
    if any(not name or not name.replace("_", "").replace("-", "").isalnum() for name in names):
        raise ValueError("Candidate names must contain only letters, numbers, underscores or hyphens.")
    if type(max_epochs) is not int or max_epochs < 1 or not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("Set positive max_epochs and a finite positive budget_seconds.")
    if set(configs) - set(candidates):
        raise ValueError("Model overrides must name a requested neural candidate.")
    state = {
        "source": str(source),
        "holdout": {**(holdout or {}), "seed": seed},
        "configs": configs,
        "identity": {
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(plan_path),
            "versions": versions(),
            "device": forecasting_device(device),
            "seed": seed,
            "max_epochs": max_epochs,
            "budget_seconds": budget_seconds,
            "candidates": list(candidates),
            "external": {name: adapter.metadata for name, adapter in external.items()},
        },
    }
    with lock_run(output, resume) as state_path:
        bound_plan = output / "plan.json"
        if resume:
            saved = read_json(state_path)
            if (
                state != {key: saved[key] for key in state}
                or file_sha256(bound_plan) != state["identity"]["plan_sha256"]
            ):
                raise ValueError("Resume requires the original source, plan and candidate settings.")
            if (output / "manifest.json").exists():
                selected, _, _ = read_receipts(output, selection=True)
                return selected
            state = saved
        else:
            write_bytes(bound_plan, plan_path.read_bytes())
            write_json(state_path, {**state, "commands": [list(command)]})
            state["commands"] = [list(command)]
        train, scaler = prepare_training(source, plan)
        positions, masked = build_positions(source, plan, "val", train=train, **state["holdout"])
        train_set = {"X": transform_values(train.values, scaler)}
        val_set = {"X": transform_values(masked.values, scaler), "X_ori": masked.values.copy()}
        val_set["X_ori"][positions.window_mask] = positions.truth
        val_set["X_ori"] = transform_values(val_set["X_ori"], scaler)
        tables = baseline_tables(val_set["X"], positions, scaler)
        rows = [_evaluated(_record(name, "fit_free"), table, positions, scaler) for name, table in tables.items()]
        used = recorded_budget(output)
        for index, name in enumerate(candidates):
            row, table, used = _train_one(
                name,
                output / "candidates" / name,
                train_set,
                val_set,
                positions,
                scaler,
                state,
                (budget_seconds - used) / (len(candidates) - index),
                used,
                resume=resume,
            )
            rows.append(row)
            if table is not None:
                tables[name] = table
        for name, adapter in external.items():
            try:
                row, tables[name] = _measure_external(name, adapter, train, masked, positions, scaler)
            except Exception as error:  # noqa: BLE001 - preserve the other fitted candidates and the baselines
                row = _record(
                    name, "fitted", status="failed", message=f"{type(error).__name__}: {error}", **adapter.metadata
                )
            rows.append(row)
        ranked = _rank(rows)
        result = {
            "status": "selected",
            "selected_method": ranked[0]["method"],
            "holdout": positions.settings,
            "counts": positions.counts,
            "scaler_sha256": state_sha256(scaler),
            "candidates": [*ranked, *(row for row in rows if row["status"] != "evaluated")],
            "budget": {"seconds": budget_seconds, "used_seconds": used},
        }
        receipt = write_tables(output / "val_imputations.csv", positions, tables)
        if positions.settings["pattern"] == "natural":
            receipt["holdout"] = positions.settings
        write_json(output / "selection.json", result)
        write_manifest(output, state, plan.get("temporal_result"), [], receipt, protocol="imputation")
        return result


def test_run(output, *, external=None, force=False, command=(), rescore=False, reason=None):
    """Score the frozen validation candidates on their held-out mask."""
    output = Path(output)
    external = external or {}
    with run_lock(output):
        manifest, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        if identity["external"] != {name: adapter.metadata for name, adapter in external.items()}:
            raise ValueError("Test requires the same fitted candidates and versions used in selection.")
        with scoring_attempt(
            output,
            manifest,
            None,
            command,
            rescore=rescore or force,
            reason=reason,
            test_artifacts=IMPUTATION_TEST_ARTIFACTS,
        ) as manifest:
            train, scaler = prepare_training(source, plan)
            if state_sha256(scaler) != selection["scaler_sha256"]:
                raise ValueError("Training scaler differs from the selected run.")
            positions, masked = build_positions(source, plan, "test", train=train, **state["holdout"])
            inputs = transform_values(masked.values, scaler)
            tables = baseline_tables(inputs, positions, scaler)
            rows = []
            selected = selection["selected_method"]
            for record in selection["candidates"]:
                if record["status"] != "evaluated":
                    continue
                name, kind = record["method"], record["kind"]
                entry = {
                    key: value for key, value in record.items() if key not in ("score", "config", "elapsed_seconds")
                }
                try:
                    if kind == "trained":
                        model = build_model(model_class(name), record["config"], identity["device"], identity["seed"])
                        model.load(str(output / "candidates" / name / "model.pypots"))
                        tables[name] = window_table(model, inputs, positions, scaler)
                    if kind == "fitted":
                        row, tables[name] = _measure_external(name, external[name], train, masked, positions, scaler)
                    else:
                        row = _evaluated(entry, tables[name], positions, scaler)
                    rows.append(row)
                except Exception as error:
                    if name == selected or name in BASELINES:
                        raise
                    tables.pop(name, None)
                    rows.append({**entry, "status": "failed", "message": f"{type(error).__name__}: {error}"})
            result = {
                "status": "tested",
                "selected_method": selected,
                "holdout": positions.settings,
                "counts": positions.counts,
                "candidates": rows,
            }
            receipt = write_tables(output / "test_imputations.csv", positions, tables)
            if positions.settings["pattern"] == "natural":
                receipt["holdout"] = positions.settings
            write_json(output / "test.json", result)
            complete_test(output, manifest, receipt, protocol="imputation", test_artifacts=IMPUTATION_TEST_ARTIFACTS)
            return result
