"""Run a frozen AI4TS anomaly protocol with neural and external candidates."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.evaluation.anomaly import ANOMALY_TEST_ARTIFACTS, build_plan, build_positions, rank_csv, score
from ai4ts.evaluation.receipts import (
    artifact_hashes,
    complete_test,
    read_json,
    read_receipts,
    read_run,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.tables import prediction_table, write_tables

from ...forecasting.backtest.artifacts import lock_run, read_candidate, run_lock, versions
from ...forecasting.backtest.attempts import scoring_attempt
from ...forecasting.backtest.candidates import forecasting_device
from .candidates import neural_scores


@dataclass(frozen=True)
class ExternalCandidate:
    """Describe an external detector called with unlabelled observations only."""

    kind: str
    predict: Callable
    metadata: dict
    describe: Callable | None = None


def _identity(external):
    return {name: {"kind": adapter.kind, **adapter.metadata} for name, adapter in external.items()}


def _run_one(name, folder, inputs, positions, state, external, budget, *, testing=False, threshold=None):
    adapter = external.get(name)
    row = {"method": name, "kind": adapter.kind if adapter else "trained", "status": "evaluated"}
    if adapter:
        row["details"] = adapter.metadata
    started = monotonic()
    table = None
    try:
        if adapter:
            if adapter.describe is not None:
                row["details"] = {
                    **adapter.metadata,
                    "reference_modes": {item.entity: adapter.describe(item) for item in inputs},
                }
            scores = [np.asarray(adapter.predict(item)) for item in inputs]
            if any(array.shape != (len(item.values),) for array, item in zip(scores, inputs)):
                raise ValueError("External detector must return one score per evaluation row of each entity.")
            values = np.concatenate(scores)
        else:
            values, details = neural_scores(
                name, inputs, folder, state, budget, load=testing and state["mode"] == "point"
            )
            row["details"] = details
        table = prediction_table(positions, values)
        if state["mode"] != "unlabelled":
            row["metrics"] = score(table, positions, threshold=threshold)
    except Exception as exc:
        if row["kind"] == "fit_free":
            raise
        row.update(status="failed", message=f"{type(exc).__name__}: {exc}")
        table = None
    row["elapsed_seconds"] = monotonic() - started
    return row, table


def _primary(row):
    metrics = row["metrics"]
    value = metrics.get("point_pr_auc", metrics.get("top1_accuracy"))
    return (-value if value is not None else float("inf"), -metrics.get("point_f1", 0), row["method"])


def select(
    source,
    output,
    *,
    plan=None,
    candidates=(),
    external=None,
    configs=None,
    max_epochs=10,
    budget_seconds=1800,
    window=32,
    device="cpu",
    resume=False,
    command=(),
):
    """Prepare positions and fit all requested candidates on the validation side."""
    source, output = Path(source).resolve(), Path(output).resolve()
    plan = build_plan(source) if plan is None else plan
    external, configs = external or {}, configs or {}
    names = [*external, *candidates]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not name.replace("_", "").replace("-", "").isalnum() for name in names)
    ):
        raise ValueError("Use distinct nonempty anomaly candidate names with letters, numbers, underscores or hyphens.")
    if set(configs) - set(candidates):
        raise ValueError("Only requested neural candidates accept constructor overrides.")
    if any(adapter.kind not in ("fit_free", "fitted") for adapter in external.values()):
        raise ValueError("External candidate kinds must be fit_free or fitted.")
    if type(window) is not int or window < 2 or type(max_epochs) is not int or max_epochs < 1:
        raise ValueError("Use window >= 2 and max_epochs >= 1.")
    if not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("Use a finite positive training budget.")
    with lock_run(output, resume) as state_path:
        bound_plan = output / "plan.json"
        if resume:
            if plan != read_json(bound_plan):
                raise ValueError("Resume requires the original anomaly plan.")
        else:
            write_json(bound_plan, plan)
        identity = {
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(bound_plan),
            "versions": versions(),
            "seed": plan["seed"],
            "device": forecasting_device(device),
            "window": window,
            "max_epochs": max_epochs,
            "budget_seconds": budget_seconds,
            "neural": list(candidates),
            "external": _identity(external),
        }
        state = {
            "source": str(source),
            "mode": plan["mode"],
            "identity": identity,
            "configs": configs,
            "commands": [list(command)],
        }
        if resume:
            saved = read_json(state_path)
            if {**saved, "commands": state["commands"]} != state:
                raise ValueError("Resume requires the original source, candidates, runtime and settings.")
            state = saved
            if (output / "manifest.json").is_file():
                result, _, _ = read_receipts(output, selection=True)
                return result
        else:
            write_json(state_path, state)
        positions, inputs = build_positions(source, plan, "val")
        rows, tables = [], {}
        remaining, trainers = budget_seconds, len(candidates)
        for name in names:
            folder = output / "candidates" / name
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "result.json").is_file():
                row = read_candidate(folder)
                table = (
                    prediction_table(positions, np.load(folder / "scores.npy", allow_pickle=False))
                    if row["status"] == "evaluated"
                    else None
                )
            else:
                allotted = remaining / trainers if name in candidates else None
                row, table = _run_one(name, folder, inputs, positions, state, external, allotted)
                if table is not None:
                    np.save(folder / "scores.npy", table.values, allow_pickle=False)
                write_json(folder / "result.json", {**row, "artifact_hashes": artifact_hashes(folder)})
            rows.append(row)
            if table is not None:
                tables[name] = table
            if name in candidates:
                remaining -= row["elapsed_seconds"]
                trainers -= 1
        if not tables:
            raise ValueError("All anomaly candidates failed. Inspect the candidate result receipts.")
        ranked = plan["mode"] == "unlabelled"
        selected = (
            None if ranked else min((row for row in rows if row["status"] == "evaluated"), key=_primary)["method"]
        )
        if ranked:
            rank_csv(output / "ranks.csv", positions, tables, plan["anomaly_rate"])
        result = {
            "status": "ranked" if ranked else "selected",
            "selected_method": selected,
            "plan": plan,
            "candidates": rows,
        }
        if ranked:
            result["message"] = "Accuracy cannot be measured without labels."
        receipt = write_tables(output / "val_anomaly_scores.csv", positions, tables)
        write_json(output / "selection.json", result)
        write_manifest(output, state, None, [], receipt, protocol="anomaly")
        return result


def test_run(output, *, external=None, force=False, command=(), rescore=False, reason=None):
    """Open the held-out role once and score the frozen validation candidates."""
    output = Path(output)
    external = external or {}
    with run_lock(output):
        manifest, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        if state["mode"] == "unlabelled":
            raise ValueError("There is no test access or accuracy without labels.")
        if identity["external"] != _identity(external) or identity["versions"] != versions():
            raise ValueError("Test requires the same candidate versions and settings as validation.")
        with scoring_attempt(
            output,
            manifest,
            None,
            command,
            rescore=rescore or force,
            reason=reason,
            test_artifacts=ANOMALY_TEST_ARTIFACTS,
        ) as manifest:
            positions, inputs = build_positions(source, plan, "test")
            rows, tables = [], {}
            validated = [row for row in selection["candidates"] if row["status"] == "evaluated"]
            remaining = identity["budget_seconds"]
            trainers = sum(row["kind"] == "trained" for row in validated)
            for row in validated:
                name = row["method"]
                trained = row["kind"] == "trained"
                result, table = _run_one(
                    name,
                    output / "candidates" / name,
                    inputs,
                    positions,
                    state,
                    external,
                    remaining / trainers if trained else None,
                    testing=True,
                    threshold=row["metrics"].get("threshold"),
                )
                if trained:
                    remaining -= result["elapsed_seconds"]
                    trainers -= 1
                if table is None and name == selection["selected_method"]:
                    raise ValueError(f"The selected candidate {name} failed on test: {result['message']}")
                if table is not None:
                    tables[name] = table
                rows.append(result)
            result = {
                "status": "tested",
                "selected_method": selection["selected_method"],
                "plan": plan,
                "candidates": rows,
            }
            receipt = write_tables(output / "test_anomaly_scores.csv", positions, tables)
            write_json(output / "test.json", result)
            complete_test(output, manifest, receipt, protocol="anomaly", test_artifacts=ANOMALY_TEST_ARTIFACTS)
            return result
