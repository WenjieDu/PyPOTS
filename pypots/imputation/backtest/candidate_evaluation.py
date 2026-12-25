"""Train or evaluate an imputation candidate and record validation results."""

# License: BSD-3-Clause

from dataclasses import replace
from time import monotonic

import numpy as np
from ai4ts.evaluation.imputation import score
from ai4ts.evaluation.receipts import artifact_hashes, write_json
from ai4ts.evaluation.tables import prediction_table

from ...forecasting.backtest.artifacts import progress, read_candidate
from ...forecasting.backtest.budget import training_end
from .candidates import IneligibleImputer, build_model, candidate_config, model_class, window_table


def _record(method, kind, **details):
    return {"method": method, "kind": kind, "source": "agentictsa" if kind == "fitted" else "pypots", **details}


def _evaluated(record, table, positions, scaler):
    return {**record, "status": "evaluated", "score": score(table, positions, scaler)}


def predict_fitted_queries(adapter, train, queries):
    """Give a fitted candidate one raw-unit causal query at a time."""
    return np.concatenate(
        [
            adapter.predict(
                train,
                replace(
                    queries,
                    values=queries.values[i : i + 1],
                    rows=queries.rows[i : i + 1],
                    entities=queries.entities[i : i + 1],
                ),
            )
            for i in range(len(queries.values))
        ]
    )


def _measure_external(method, adapter, train, split, positions, scaler):
    started = monotonic()
    record = _record(method, "fitted", **adapter.metadata)
    values = (
        positions.from_queries(predict_fitted_queries(adapter, train, split))
        if positions.settings["context"] == "causal"
        else positions.from_windows(adapter.predict(train, split))
    )
    table = prediction_table(positions, values)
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
            model._backtest_budget_remaining = lambda: seconds - (monotonic() - started)
            model._epoch_callback = lambda epoch: progress(
                folder.parents[1],
                "epoch",
                name,
                epoch=epoch,
                budget_seconds=settings["budget_seconds"],
                budget_used_seconds=used + monotonic() - started,
            )
            model.fit(train, val)
            table = window_table(model, val["X"], positions, scaler)
            record = _evaluated(record, table, positions, scaler)
            record.update(
                config=config,
                n_parameters=sum(param.numel() for param in model.model.parameters()),
                **training_end(model, config["epochs"]),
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
    progress(
        folder.parents[1], record["status"], name, budget_seconds=settings["budget_seconds"], budget_used_seconds=used
    )
    write_json(folder / "result.json", {**record, "artifact_hashes": artifact_hashes(folder, ("result.json",))})
    return record, table, used


def _rank(rows):
    return sorted(
        (row for row in rows if row["status"] == "evaluated"),
        key=lambda row: (row["score"]["pooled_standardized_mae"], row.get("n_parameters", 0), row["method"]),
    )
