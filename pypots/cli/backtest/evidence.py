"""Read-only lifecycle evidence for backtest CLI responses."""

import hashlib
import json
import math
import re
from datetime import datetime

from ...utils import tsa_cli_core as core
from ..agent_contract import PAYLOADS

SAMPLES = ("classification", "clustering")
INVALID = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def require(valid, field):
    if not valid:
        raise ValueError(f"Invalid or inconsistent {field}")


def unique(items, *keys):
    require(isinstance(items, list), "record list")
    seen = set()
    for item in items:
        key = tuple(item[k] for k in keys)
        require(all(isinstance(k, str) and k for k in key) and key not in seen, keys)
        seen.add(key)
    return items


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate record key")
    return obj


def read(path, expected=None):
    contents = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(contents).hexdigest() == expected, path.name)
    value = json.loads(contents, object_pairs_hook=_object)
    require(isinstance(value, dict), path.name)
    return value


def fields(task, verb):
    command = f"backtest {verb}" if task == "forecast" else f"backtest {task} {verb}"
    return core.load_registry(PAYLOADS)["commands"][command]["outcomes"]["ok"]["properties"]


def validate(schema, value):
    errors = core.payload_value_problems(schema, value, strict=True)
    require(not errors, errors[0] if errors else "record")


def pick(source, keys):
    return {key: source[key] for key in keys if key in source}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _identity(run, task, manifest, evidence):
    evidence["checking"] = "run.json", "run_identity"
    hashes = manifest["artifacts"] if manifest else {}
    complete = manifest and manifest["selection_status"] == "completed"
    state = read(run / "run.json", hashes["run.json"] if complete else None)
    identity = state["identity"]
    require(
        isinstance(state["source"], str)
        and state["source"]
        and isinstance(state["commands"], list)
        and state["commands"],
        "run.json",
    )
    require(
        _positive(identity["budget_seconds"])
        and isinstance(identity["versions"], dict)
        and type(identity["seed"]) is int,
        "run identity",
    )
    for key in ("plan_sha256", "source_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", identity[key]) and (not manifest or manifest[key] == identity[key]), key)
    if complete:
        require(hashes["plan.json"] == identity["plan_sha256"], "plan binding")
    if task == "forecast":
        require(
            isinstance(state["candidates"], dict) and isinstance(identity["variants"], list) and identity["variants"],
            "forecast variants",
        )
    if not complete and task == "forecast" and not (run / "plan.json").exists():
        return state, None
    evidence["checking"] = "plan.json", "binding"
    plan = read(run / "plan.json", identity["plan_sha256"])
    if task in SAMPLES:
        require(identity["task"] == plan["protocol"] == task and type(plan["has_labels"]) is bool, "sample protocol")
    elif task == "anomaly":
        require(plan["mode"] == state["mode"] and plan["mode"] in ("single", "point", "unlabelled"), "anomaly mode")
    else:
        require(
            plan["request"]["task"] == ("forecasting" if task == "forecast" else task) and plan["status"] == "ready",
            "plan task",
        )
    source = plan.get("source", plan)
    require(source.get("sha256", plan.get("source_sha256")) == identity["source_sha256"], "plan source")
    if task == "forecast":
        from ...forecasting.backtest.inputs import check_schedule

        check_schedule(state, plan)
    return state, plan


def _started(run, task, evidence):
    if not (run / "progress.jsonl").is_file() or task not in ("forecast", *SAMPLES):
        return False
    state, _ = _identity(run, task, None, evidence)
    evidence["checking"] = "progress.jsonl", "progress"
    identity = state["identity"]
    if task == "forecast":
        from ...forecasting.backtest.inputs import scheduled_variants

        names = {f"{n}/{v}" for n in state["candidates"] for v in scheduled_variants(identity, n)}
    else:
        names = set(identity["candidates"]) | set(identity["external"])
    started = False
    with (run / "progress.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            datetime.fromisoformat(event["timestamp"])
            spent = event["budget_seconds_used"]
            require(type(spent) in (int, float) and math.isfinite(spent) and spent >= 0, "selection progress")
            if (
                task == "forecast"
                and event["event"] == "selection_started"
                and event["method"] is None
                or event["method"] in names
                and event["event"]
                in (
                    "started",
                    "epoch",
                    "training",
                    "completed",
                    "reused",
                    "evaluated",
                    "failed",
                    "ineligible",
                )
            ):
                started = True
    return started


def _estimate(run):
    from ...forecasting.backtest.inputs import check_estimate_schedule

    estimate = read(run / "estimate.json")
    schema = fields("forecast", "select")
    require(estimate["status"] == "estimated" and _positive(estimate["budget_seconds"]), "estimate")
    require(estimate["estimate_scope"] in ("anchor_configurations", "candidate_configurations"), "estimate scope")
    validate(schema["estimated_seconds"], estimate["estimated_seconds"])
    rows = unique(estimate["candidates"], "method")
    require(rows, "estimate candidates")
    check_estimate_schedule(estimate)
    validate(schema["candidates"], [pick(row, schema["candidates"]["items"]["properties"]) for row in rows])
    for row in rows:
        require(
            row["method"] == f"{row['model']}/{row['variant']}" and row["time_share_seconds"] >= 0, "estimate candidate"
        )
        if row["predicted_outcome"] is None:
            require(row.get("status") and row.get("message"), "probe failure")
        else:
            require(row["estimated_seconds"] >= 0 and _positive(row["seconds_per_epoch"]), "epoch cost")
    require(estimate["estimated_seconds"] == sum(r.get("estimated_seconds", 0) for r in rows), "estimate total")
    return estimate


def _receipt(task, plan, value, *, selected=None):
    from ..workflows.backtest_presentation import GUIDANCE, _cost_rows, _validation_rows, test_comparisons
    from .payloads import _budget, task_result

    testing = selected is not None
    schema = fields(task, "test" if testing else "select")
    winner = value["selected_method"]
    if testing:
        require(
            winner == selected["selected_method"]
            and value["status"] == ("completed" if task == "forecast" else "tested"),
            "test winner",
        )
    else:
        cap, used = ("budget_seconds", "budget_seconds_used") if task == "forecast" else ("seconds", "used_seconds")
        require(_positive(value["budget"][cap]), "selection budget")
        validate(schema["budget_used_seconds"], value["budget"][used])
    if task == "forecast":
        if testing:
            metrics = schema["metrics"]
            others = value["non_selected_candidates"]
            expected = {r["method"] for r in selected["candidates"] if r["status"] in ("trained", "evaluated")}
            require(others.keys() == expected - {winner}, "test candidates")
            require(value["baselines"].keys() == {r["method"] for r in selected["baselines"]}, "test baselines")
            require(value["comparison"].keys() == value["baselines"].keys(), "test comparisons")
            if winner in value["baselines"]:
                require(value["selected"] == value["baselines"][winner], "selected baseline")
            scored = [value["selected"], *value["baselines"].values()]
            for row in others.values():
                if row.get("status") == "failed":
                    require(all(isinstance(row[k], str) for k in ("error_type", "message")), "candidate failure")
                else:
                    scored.append(row)
            entity_fields = fields(task, "show")["rows"]["items"]["properties"]
            for row in scored:
                validate(metrics, pick(row["metrics"], metrics["properties"]))
                for scores in row["metrics"]["per_entity"].values():
                    require(scores.keys() == {"mae", "rmse", "scored_positions"}, "entity score")
                    for key, number in scores.items():
                        validate(entity_fields[key], number)
            validate(schema["comparisons"], test_comparisons(value["comparison"]))
            return
        require(
            value["protocol"]["task"] == "forecasting" and value["protocol"]["evaluation_role"] == "val",
            "forecast protocol",
        )
        rows = unique([*value["baselines"], *value["candidates"]], "method")
        names = {r["method"] for r in value["baselines"]}
        require(value["status"] == ("baseline_selected" if winner in names else "model_selected"), "selection status")
        require(
            names and any(r["method"] == winner and r["status"] in ("trained", "evaluated") for r in rows),
            "forecast winner",
        )
        require(isinstance(value["baselines"], list) and isinstance(value["candidates"], list), "selection rows")
        validate(
            schema["validation"],
            [
                {**pick(r, ("method", "status", "message")), "macro_mae": r.get("validation", {}).get("macro_mae")}
                for r in rows
            ],
        )
        for row in rows:
            if row["status"] in ("trained", "evaluated"):
                validate(fields(task, "test")["metrics"], pick(row["validation"], ("macro_mae", "macro_rmse")))
        # Every value that select or show publishes from this record, as the section builders present it.
        show = fields(task, "show")
        for key, number in _budget(value["budget"]).items():
            for published in (schema, show):
                if key in published:
                    validate(published[key], number)
        for row in [*_validation_rows(value, machine=True), *_cost_rows(value)]:
            validate(show["rows"]["items"], row)
        for key in GUIDANCE.values():
            entries = unique(value["next_steps"].get(key, []), "method")
            validate(schema[key], [pick(r, schema[key]["items"]["properties"]) for r in entries])
        return
    rows = unique(value["candidates"], "method")
    measured = {r["method"] for r in rows if r["status"] == "evaluated"}
    word = "selected"
    if task == "anomaly":
        require(value["plan"] == plan, "anomaly plan")
        if plan["mode"] == "unlabelled":
            word = "ranked"
    elif task == "clustering" and not plan["has_labels"]:
        word = "evaluated_without_selection"
    if task == "imputation":
        require(value["holdout"]["role"] == ("test" if testing else "val"), "holdout role")
    require(measured and (winner in measured if word == "selected" else winner is None), "selected method")
    require(testing or value["status"] == word, "selection status")
    public = task_result(value, task)
    if task in SAMPLES:
        require(public["n_samples"] == len(plan["roles"]["test" if testing else "val"]), "sample count")
    if task == "imputation":
        require("counts" in public, "imputation counts")
    for key, item in pick(public, schema).items():
        validate(schema[key], item)
    for row in public["candidates"]:
        if row["method"] in measured and word != "ranked":
            require(row.get("score"), "candidate score")
            if task == "anomaly":
                keys = (
                    {"series", "hits", "top1_accuracy"}
                    if plan["mode"] == "single"
                    else {"points", "positive_points", "events", "point_pr_auc", "point_f1", "threshold"}
                )
                require(keys <= row["score"].keys(), "anomaly score")


TABLES = {
    "forecast": "forecasts",
    "anomaly": "anomaly_scores",
    "classification": "predictions",
    "clustering": "predictions",
    "imputation": "imputations",
}


def _test(run, task, plan, selection, attempt, protocol):
    from ai4ts.data_protocols.preparation.registry import file_sha256

    directory = run / attempt.get("directory", ".")
    hashes = attempt["artifacts"]
    table = f"test_{TABLES[task]}.csv"
    names = {"test.json", table}
    if task == "forecast":
        names.add("test_registry.json")
    require(hashes.keys() == names, "test inventory")
    for name in names - {"test.json"}:
        require(file_sha256(directory / name) == hashes[name], name)
    if not attempt.get("sealed_late") and ("mode" in attempt or protocol):
        require(
            protocol
            and protocol["table_sha256"] == hashes[table]
            and re.fullmatch("[a-f0-9]{64}", protocol["positions_sha256"]),
            "test protocol",
        )
    result = read(directory / "test.json", hashes["test.json"])
    _receipt(task, plan, result, selected=selection)
    return directory / "test.json", result


def inspect(run, task, evidence):
    """Bind the deciding receipt, without recovery writes or reads of models or source data."""
    from ai4ts.evaluation.receipts import inspect_test_state

    evidence["checking"] = "manifest.json", "manifest"
    path = run / "manifest.json"
    require(not (run / ".selection-commit.json").exists(), "pending selection")
    if not path.exists():
        if (run / "run.json").exists() or (run / "progress.jsonl").exists():
            if _started(run, task, evidence):
                return "selecting"
            return None
        if task == "forecast" and (run / "estimate.json").exists():
            evidence["checking"] = "estimate.json", "estimate"
            evidence["estimate"] = _estimate(run)
            return "estimated"
        return None
    manifest = read(path)
    require(manifest["version"] == 2 and manifest["selection_status"] in ("incomplete", "completed"), "manifest")
    require([k for k in manifest if k.endswith("_protocol")] == [task + "_protocol"], "run protocol")
    state, plan = _identity(run, task, manifest, evidence)
    evidence["checking"] = "manifest.json", "manifest"
    protocol = manifest[task + "_protocol"]["val"]
    hashes = manifest["artifacts"]
    require(
        protocol["table_sha256"] == hashes[f"val_{TABLES[task]}.csv"]
        and re.fullmatch("[a-f0-9]{64}", protocol["positions_sha256"]),
        "validation protocol",
    )
    if "test_attempt_version" in manifest:
        version = manifest["test_attempt_version"]
        require(type(version) is int and version == 1, "attempt version")
    active = manifest["active_test"]
    entries = manifest["test_access"]
    require(
        isinstance(entries, list) and (active is None or type(active) is int and 0 <= active < len(entries)),
        "active_test",
    )
    if manifest["selection_status"] == "incomplete":
        require(
            active is None
            and all(a["status"] == "failed" for a in entries)
            and "test" not in manifest[task + "_protocol"],
            "incomplete selection",
        )
        return "selecting"
    digest = hashes["selection.json"]
    evidence["checking"] = "selection.json", "selection"
    selection = read(run / "selection.json", digest)
    require(
        selection["budget"]["budget_seconds" if task == "forecast" else "seconds"]
        == state["identity"]["budget_seconds"],
        "budget binding",
    )
    if task == "forecast":
        from ...forecasting.backtest.inputs import check_schedule

        check_schedule(state, plan, selection, output=run)
        require(
            selection["protocol"]["positions_sha256"] == protocol["positions_sha256"]
            and selection["protocol"]["version"] == protocol["version"] == 1,
            "forecast positions",
        )
    _receipt(task, plan, selection)
    evidence["selection"] = selection
    evidence["checking"] = "manifest.json", "test_ledger"
    for i, item in enumerate(entries):
        require(item["status"] in ("started", "failed", "completed", "incomplete"), "attempt status")
        if "directory" in item:
            require(item["directory"] in (f".test-attempts/{i}", f".test-attempts/{i + 1}"), "attempt directory")
        if "number" in item or "mode" in item:
            require(
                item["mode"] in ("first", "retry", "exploratory") and type(item.get("exploratory", False)) is bool,
                "attempt mode",
            )
            if item.get("exploratory"):
                require(item.get("directory") == f".test-attempts/{i + 1}", "exploratory directory")
            else:
                require("directory" not in item, "confirmatory directory")
            require(
                type(item["number"]) is int
                and item["number"] == i + 1
                and (item["mode"] == "exploratory") == item.get("exploratory", False),
                "attempt identity",
            )
        if item["status"] in ("completed", "started"):
            require(item["selection_sha256"] == digest, "attempt selection")
    effective, ledger = inspect_test_state(run, manifest)
    require(ledger is not None, "pending selection")
    attempts = ledger["attempts"]
    if (
        evidence.get("written_exploratory")
        and attempts
        and attempts[-1].get("exploratory")
        and attempts[-1]["status"] == "completed"
    ):
        evidence["checking"] = "test.json", "test_receipt"
        evidence["exploratory"] = _test(run, task, plan, selection, attempts[-1], attempts[-1].get("protocol_receipt"))
    evidence["checking"] = "manifest.json", "test_ledger"
    facts = {"test_accesses": len(attempts), "test_used": ledger["used"], "retry_allowed": ledger["retry_allowed"]}
    if ledger["used"]:
        current = ledger["confirmatory"]
        if "exploratory" in evidence or current is None and any(a.get("unrecoverable") for a in attempts):
            evidence["facts"] = facts
        require(
            current and current["selection_sha256"] == digest and not current.get("exploratory"), "confirmatory receipt"
        )
        require(
            active == effective["active_test"]
            or (active is None and current.get("sealed_late") and entries[-1]["status"] == "started"),
            "active_test",
        )
        if not current.get("directory"):
            require(
                all(effective["artifacts"].get(k) == v for k, v in current["artifacts"].items()),
                "active test inventory",
            )
        evidence["checking"] = "test.json", "test_receipt"
        evidence["test"] = _test(run, task, plan, selection, current, manifest[task + "_protocol"].get("test"))
        word = "tested"
    else:
        require(active is None and "test" not in manifest[task + "_protocol"], "active_test")
        word = "selected" if task == "forecast" else selection["status"]
    evidence["checking"] = "manifest.json", "binding"
    require(read(path) == manifest, "manifest changed during inspection")
    evidence["facts"] = facts
    return word
