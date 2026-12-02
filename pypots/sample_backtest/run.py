"""Reuse backtest locks and test receipts for classification and clustering."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.evaluation.receipts import (
    artifact_hashes,
    check_artifacts,
    complete_test,
    read_json,
    read_receipts,
    read_run,
    write_bytes,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.samples import (
    SAMPLE_TEST_ARTIFACTS,
    build_positions,
    load_split,
    prediction_table,
    read_tables,
    score,
    validate_source,
    write_tables,
)

from ..forecasting.backtest.artifacts import lock_run, progress, read_candidate, run_lock, versions
from ..forecasting.backtest.attempts import scoring_attempt
from ..forecasting.backtest.candidates import forecasting_device
from .candidates import IneligibleSampleCandidate, SamplePrediction, fit_neural, ineligible_models, predict_neural


@dataclass(frozen=True)
class SampleCandidate:
    """External adapter receiving training input and label-free evaluation measurements."""

    predict: Callable[..., SamplePrediction]
    metadata: dict
    kind: str = "fitted"


def _description(external):
    return {name: {"kind": adapter.kind, **adapter.metadata} for name, adapter in external.items()}


def _evaluate(result, positions):
    table = prediction_table(
        positions, result.predictions, probabilities=result.probabilities, features=result.features
    )
    return table, score(table, positions)


def _validation_candidate(name, root, positions, *, evaluate, metadata, seconds):
    folder = root / name
    if folder.is_dir():
        record = read_candidate(folder)
        receipt = record.pop("validation_receipt", None)
        table = read_tables(folder / "validation.csv", positions, [name], receipt)[name] if receipt else None
        return record, table
    started = monotonic()
    row = {"method": name, **metadata}
    table, receipt = None, None
    with TemporaryDirectory(dir=root, prefix=f".{name}-") as temporary:
        staging = Path(temporary) / "candidate"
        staging.mkdir()
        try:
            if row["kind"] != "fit_free" and not row.get("baseline") and seconds <= 0:
                row["status"] = "over_budget"
            else:
                result, details = evaluate(staging)
                table, metrics = _evaluate(result, positions)
                receipt = write_tables(staging / "validation.csv", positions, {name: table})
                row.update(details, status="evaluated", score=metrics)
        except IneligibleSampleCandidate as error:
            row.update(status="ineligible", message=str(error))
        except Exception as error:  # noqa: BLE001 - isolate candidate failures
            row.update(status="failed", message=f"{type(error).__name__}: {error}")
        if row["status"] != "evaluated":
            table, receipt = None, None
            for item in staging.iterdir():
                item.unlink()
        row["elapsed_seconds"] = monotonic() - started
        write_json(
            staging / "result.json",
            {**row, "validation_receipt": receipt, "artifact_hashes": artifact_hashes(staging)},
        )
        staging.rename(folder)
    return row, table


def _ranking(rows, plan):
    metric = "macro_f1" if plan["protocol"] == "classification" else "ari"
    evaluated = [row for row in rows if row["status"] == "evaluated"]
    if plan["has_labels"]:
        evaluated.sort(key=lambda row: (-row["score"][metric], row["method"]))
    return [*evaluated, *(row for row in rows if row["status"] != "evaluated")]


def select(
    source,
    plan_path,
    output,
    *,
    task,
    candidates=(),
    external=None,
    configs=None,
    max_epochs=20,
    budget_seconds=1800,
    device="cpu",
    seed=None,
    resume=False,
    command=(),
):
    """Fit requested candidates and compare them on the frozen validation role."""
    source, plan_path, output = (Path(item).resolve() for item in (source, plan_path, output))
    plan = read_json(plan_path)
    if plan["protocol"] != task or (seed is not None and seed != plan["seed"]):
        raise ValueError("The task and seed must agree with the sample plan.")
    validate_source(source, plan)
    external, configs = external or {}, configs or {}
    candidates = list(candidates)
    names = [*external, *candidates]
    if (
        not names
        or len(set(names)) != len(names)
        or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or "__" in name or name in {"sample", "truth"}
            for name in names
        )
    ):
        raise ValueError("Supply distinct candidate names using letters, numbers, underscores or hyphens.")
    if set(configs) - set(candidates) or any(not isinstance(value, dict) for value in configs.values()):
        raise ValueError("Configs must map requested neural candidate names to constructor options.")
    if type(max_epochs) is not int or max_epochs < 1 or not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("Set positive max_epochs and a finite positive budget_seconds.")
    identity = {
        "source_sha256": plan["source_sha256"],
        "plan_sha256": file_sha256(plan_path),
        "versions": {**versions(), "scikit-learn": version("scikit-learn")},
        "device": forecasting_device(device),
        "seed": plan["seed"],
        "task": task,
        "candidates": candidates,
        "external": _description(external),
        "max_epochs": max_epochs,
        "budget_seconds": budget_seconds,
    }
    state = {"source": str(source), "identity": identity, "configs": configs}
    with lock_run(output, resume) as state_path:
        bound_plan = output / "plan.json"
        if resume:
            saved = read_json(state_path)
            if state != {key: saved[key] for key in state} or file_sha256(bound_plan) != identity["plan_sha256"]:
                raise ValueError("Resume requires the original source, plan and candidate settings.")
            if (output / "manifest.json").exists():
                check_artifacts(output, read_json(output / "manifest.json"))
                return read_receipts(output, selection=True)[0]
            state = saved
        else:
            write_bytes(bound_plan, plan_path.read_bytes())
            state["commands"] = [list(command)]
            write_json(state_path, state)
        train, val = (load_split(source, plan, role) for role in ("train", "val"))
        positions = build_positions(source, plan, "val")
        root = output / "candidates"
        root.mkdir(exist_ok=True)
        rows, tables, used = [], {}, 0.0
        remaining = len(candidates)
        for name in names:
            adapter = external.get(name)
            if adapter is None:
                seconds = (budget_seconds - used) / remaining
                remaining -= 1

                def evaluate(folder, name=name, seconds=seconds):
                    return fit_neural(name, train, val, plan, identity, configs.get(name, {}), folder, seconds)

                metadata = {"kind": "trained", "source": "pypots"}
            else:
                seconds = budget_seconds - used

                def evaluate(_, adapter=adapter):
                    return adapter.predict(train, val.values), {}

                metadata = {"source": "agentictsa", **identity["external"][name]}
            row, table = _validation_candidate(
                name, root, positions, evaluate=evaluate, metadata=metadata, seconds=seconds
            )
            used += row["elapsed_seconds"]
            progress(output, row["status"], name, budget_seconds_used=used)
            rows.append(row)
            if table is not None:
                tables[name] = table
        if not tables:
            errors = "; ".join(f"{row['method']}: {row.get('message', row['status'])}" for row in rows)
            raise ValueError(f"No candidate produced validation predictions. {errors}")
        ranked = _ranking(rows, plan)
        result = {
            "status": "selected" if plan["has_labels"] else "evaluated_without_selection",
            "selected_method": ranked[0]["method"] if plan["has_labels"] else None,
            "sample_count": len(positions.ids),
            "candidates": ranked,
            "ineligible_models": ineligible_models(task),
            "budget": {"seconds": budget_seconds, "used_seconds": used},
        }
        receipt = write_tables(output / "val_predictions.csv", positions, tables)
        write_json(output / "selection.json", result)
        write_manifest(output, state, None, [], receipt, protocol=task)
        return result


def test_run(output, *, task, external=None, force=False, command=(), rescore=False, reason=None):
    """Score the frozen candidate set within one recorded access to test samples."""
    output, external = Path(output), external or {}
    with run_lock(output):
        manifest, source, plan = read_run(output)
        if plan["protocol"] != task:
            raise ValueError(f"Expected a {task} run, received {plan['protocol']}.")
        selection, _, _ = read_receipts(output, selection=True)
        identity = read_json(output / "run.json")["identity"]
        if identity["external"] != _description(external):
            raise ValueError("Test requires the same external adapters and versions used in selection.")
        if identity["versions"] != {**versions(), "scikit-learn": version("scikit-learn")}:
            raise ValueError("Test requires the same PyPOTS, AI4TS, Python, Torch, NumPy and scikit-learn versions.")
        validate_source(source, plan)
        with scoring_attempt(
            output,
            manifest,
            None,
            command,
            rescore=rescore or force,
            reason=reason,
            test_artifacts=SAMPLE_TEST_ARTIFACTS,
        ) as manifest:
            train = load_split(source, plan, "train")
            heldout = load_split(source, plan, "test")
            positions = build_positions(source, plan, "test")
            rows, tables = [], {}
            for row in selection["candidates"]:
                if row["status"] != "evaluated":
                    continue
                started = monotonic()
                name = row["method"]
                if name in external:
                    result = external[name].predict(train, heldout.values)
                else:
                    result = predict_neural(row, train, heldout.values, plan, identity, output / "candidates" / name)
                tables[name], metrics = _evaluate(result, positions)
                rows.append({**row, "score": metrics, "elapsed_seconds": monotonic() - started})
            result = {
                "status": "tested",
                "selected_method": selection["selected_method"],
                "sample_count": len(positions.ids),
                "candidates": rows,
            }
            receipt = write_tables(output / "test_predictions.csv", positions, tables)
            write_json(output / "test.json", result)
            complete_test(output, manifest, receipt, protocol=task, test_artifacts=SAMPLE_TEST_ARTIFACTS)
            return result
