"""Present bound backtest results before tsa-cli projection."""

import hashlib
import os
from pathlib import Path

from ...utils import tsa_cli_core as core
from ..agent_contract import TOOL, _active, _step
from ..workflows.backtest_presentation import GUIDANCE, PAGE_SIZE, test_comparisons
from .evidence import INVALID, fields, inspect, pick, read, require, unique, validate


def path(value):
    value = str(value)
    if not os.path.isabs(value) and ".." in value.replace("\\", "/").split("/"):
        value = os.path.abspath(value)
    return {"path": value, "base": "absolute" if os.path.isabs(value) else "cwd"}


def artifact(file, role, access="read", *, usable=True):
    exists = file.is_file()
    item = {"role": role, "access": access, "path": path(file), "exists": exists, "usable": exists and usable}
    if exists:
        raw = file.read_bytes()
        item.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return item


def report_check():
    """Only an invocation that reached the comparison can report findings."""
    response = _active.get()
    if response and response.backtest:
        response.backtest.compared = True


def _budget(source):
    names = {
        "seconds": "budget_seconds",
        "used_seconds": "budget_used_seconds",
        "budget_seconds_used": "budget_used_seconds",
        "policy": "budget_policy",
        "seconds_remaining": "remaining_seconds",
    }
    return {
        names.get(k, k): v
        for k, v in source.items()
        if k in names or k in ("budget_seconds", "training_seconds_used", "overrun_seconds", "stop_reasons")
    }


def _comparisons(source):
    rows = []
    for baseline, metrics in source.items():
        for metric, result in metrics.items():
            if metric == "per_feature":
                rows.extend(dict(baseline=baseline, metric=metric, feature=f, **item) for f, item in result.items())
            else:
                rows.append(dict(baseline=baseline, metric=metric, **result))
    return rows


def _details(value):
    """Drop credentials and executable hints from open model configuration."""
    if isinstance(value, list):
        return [_details(item) for item in value]
    if isinstance(value, dict):
        return {
            k: _details(v)
            for k, v in value.items()
            if not k.lower()
            .replace("-", "_")
            .endswith(
                (
                    "password",
                    "secret",
                    "token",
                    "api_key",
                    "apikey",
                    "authorization",
                    "credential",
                    "private_key",
                    "command",
                    "argv",
                )
            )
        }
    return value


def task_result(source, task):
    data = pick(source, ("selected_method", "counts", "mode", "message", "scaler_sha256", "longest_test_event", "plan"))
    if "plan" in source:
        data["mode"] = source["plan"]["mode"]
        data["plan"] = _details(source["plan"])
    if "sample_count" in source:
        data["n_samples"] = source["sample_count"]
    if "budget" in source:
        data.update(_budget(source["budget"]))
    if "comparison" in source:
        data["comparisons"] = _comparisons(source["comparison"])
    for key in ("ineligible_models", "excluded_methods"):
        if key in source:
            data["excluded_methods"] = [{"method": k, "reason": v} for k, v in source[key].items()]
    schema = fields(task, "show")
    for key in ("bootstrap", "holdout"):
        if source.get(key) is not None:
            data[key] = pick(source[key], schema[key]["properties"])
            extra = {k: v for k, v in source[key].items() if k not in data[key]}
            if extra:
                data[key + "_details"] = _details(extra)
    if "candidates" in source:
        data["candidates"] = []
        extras = []
        for item in unique(source["candidates"], "method"):
            row = pick(item, ("method", "status", "kind", "message", "elapsed_seconds", "epochs", "best_epoch"))
            raw = item.get("metrics" if task == "anomaly" else "score")
            if raw and item["status"] == "evaluated":
                score = dict(raw)
                if "hits" in score:
                    score["hits"] = [{"entity": k, "hit": v} for k, v in raw["hits"].items()]
                for name in ("feature", "entity"):
                    key = "per_" + name
                    if key in score:
                        score[key] = [{name: k, **v} for k, v in raw[key].items()]
                row["score"] = score
            data["candidates"].append(row)
            details = {k: v for k, v in item.items() if k not in row and k not in ("score", "metrics")}
            if details:
                extras.append({"method": row["method"], **details})
        if extras:
            data["candidate_details"] = _details(extras)
    return data


def _check(name, state):
    check = {"check": name, "state": state}
    if state == "passed":
        check.update(errors=0, warnings=0)
    elif state == "findings":
        check.update(errors=1)
    return check


def _stamp(file):
    try:
        info = file.stat()
        return info.st_ino, info.st_mtime_ns, info.st_size
    except OSError:
        return None


class Backtest:
    """One parsed leaf invocation. Only its callback can supply result and comparison facts."""

    def __init__(self, command, params, argv):
        self.task = "forecast" if command.count(" ") == 1 else command.split()[1]
        self.verb = command.split()[-1]
        self.params = params
        self.run = params.get("output")
        self.argv = argv
        self.hints = {}
        self.compared = False
        self.section = params.get("section")
        self.offset = params.get("offset", 0)
        self.plan = None
        if self.verb == "select" and self.run:
            self.before = _stamp(self.run / "run.json")
            self.selection = _stamp(self.run / "selection.json")
        self.manifest = _stamp(self.run / "manifest.json") if self.run else None

    def _show(self, response, section, offset=None):
        argv = [TOOL, "backtest", "show", "--run", str(self.run), "--section", section]
        if offset is not None:
            argv.extend(["--offset", str(offset)])
        response.next_steps.append(
            core.step([*argv, "--json"], requires_approval=False, why=f"Read saved {section} results.")
        )

    def _page(self, response, data, key, rows, limit, section=None):
        offset = self.offset if self.section == section and section else 0
        require(offset <= len(rows), "page offset")
        end = offset + limit
        data[key] = rows[offset:end]
        data.setdefault("pages", []).append(
            {
                "collection": key,
                "offset": offset,
                "limit": limit,
                "total": len(rows),
                "next_offset": end if end < len(rows) else None,
            }
        )
        if section and end < len(rows):
            self._show(response, section, end)

    def _forecast(self, response, data, evidence):
        source = response.data
        if "estimate" in evidence:
            estimate = evidence["estimate"]
            data.update(pick(estimate, ("budget_seconds", "estimated_seconds", "estimate_scope")))
            keys = fields("forecast", "select")["candidates"]["items"]["properties"]
            self._page(response, data, "candidates", [pick(r, keys) for r in estimate["candidates"]], 6)
            extra = [
                {"method": r["method"], **{k: v for k, v in r.items() if k not in keys}}
                for r in estimate["candidates"][:6]
            ]
            if any(len(row) > 1 for row in extra):
                data["candidate_details"] = _details(extra)
        else:
            data.update(pick(source, ("selected_method", "baselines_only", "metrics", "comparisons", "rows")))
        if "budget" in source:
            data.update(_budget(source["budget"]))
        if "comparison" in source:
            data["comparisons"] = test_comparisons(source["comparison"])
        if "validation" in source:
            rows = source["validation"]
            total = source["validation_total"]
            data.update(
                validation=rows,
                previews=[
                    {
                        "collection": "validation",
                        "shown": len(rows),
                        "total": total,
                        "rule": "First 18 in receipt order, replacing the last with the winner if absent.",
                    }
                ],
            )
            if len(rows) < total:
                self._show(response, "validation", 0)
            self._show(response, "summary")
        if "total" in source:
            require(self.offset <= source["total"], "page offset")
            data["pages"] = [
                {
                    "collection": "rows",
                    "offset": self.offset,
                    "limit": PAGE_SIZE,
                    "total": source["total"],
                    "next_offset": source["next_offset"],
                }
            ]
            if source["next_offset"] is not None:
                self._show(response, self.section, source["next_offset"])
            if "csv" in source:
                data["artifacts"].append(artifact(Path(source["csv"]), "data", "written"))
        if self.hints.get("show_section"):
            self._show(response, self.hints["show_section"])
        if self.section in ("summary", *GUIDANCE) or self.verb == "select" and "selection" in evidence:
            hints = evidence["selection"]["next_steps"]
            for section, key in GUIDANCE.items():
                if self.section == section or self.section in (None, "summary") and key in hints:
                    rows = hints.get(key, [])
                    keys = fields("forecast", "show")[key]["items"]["properties"]
                    self._page(response, data, key, [pick(r, keys) for r in rows], 8, section)
                    if section == "inconclusive":
                        start = self.offset if self.section == section else 0
                        for row in rows[start : start + 8]:
                            if row.get("command", "").startswith(TOOL + " "):
                                response.next_steps.append(_step(row["command"], row["message"]))
            if self.hints.get("add_candidates", "").startswith(TOOL + " "):
                response.next_steps.append(
                    _step(self.hints["add_candidates"], "Add candidates to the previous selection.")
                )
        notes = [
            {"text": self.hints[k]}
            for k in ("message", "tuning", "budget", "retry")
            if isinstance(self.hints.get(k), str)
        ]
        if notes:
            data["notes"] = notes

    def _checks(self, response, data, failed):
        if self.verb == "verify":
            if failed:
                category = response.diagnostics[0]["category"]
                state = "inconclusive" if category in ("INTERNAL", "ENVIRONMENT") else "findings"
                if response.diagnostics[0].get("reason") == "WORKFLOW_OCCUPIED":
                    state = "not_executed"
                data["checks"] = [_check("backtest", state)]
            else:
                source = response.data
                data["artifacts_checked"] = source.get("artifacts_checked", source.get("artifacts"))
                data["checks"] = [_check("backtest", "passed")]
                for role, checks in source.get("causal_check", {}).items():
                    for key in ("cutoff", "held_out"):
                        data["checks"].append(_check(f"causal_{role}_{key}", checks[key]))
        elif self.compared:
            data["checks"] = [_check("report", "findings" if failed else "passed")]

    def present(self, response):
        failed = any(d["severity"] == "error" for d in response.diagnostics)
        run, verb, task = self.run, self.verb, self.task
        data = {}
        evidence = {"written_exploratory": verb == "test" and not failed and self.params.get("exploratory")}
        if run is None:
            return data
        if verb == "select" and failed:
            if self.before == _stamp(run / "run.json"):
                return data
            try:
                if read(run / "run.json")["commands"][-1] != self.argv:
                    return data
            except INVALID:
                return data
            selection = run / "selection.json"
            if selection.is_file() and self.selection != _stamp(selection):
                data["artifacts"] = [artifact(selection, "incomplete_result", "left", usable=False)]
        self._checks(response, data, failed)
        try:
            if verb == "plan":
                if self.plan is None:
                    return {}
                plan = read(run)
                require(plan == self.plan, "written plan")
                if failed:
                    return {"stage": "planned", "artifacts": [artifact(run, "plan", "written")]}
                require(
                    plan["protocol"] == task
                    and response.data["counts"] == {k: len(v) for k, v in plan["roles"].items()},
                    "sample plan",
                )
                return {
                    "stage": "planned",
                    "counts": response.data["counts"],
                    "artifacts": [artifact(run, "plan", "written")],
                }
            if verb == "status" and response.data.get("status"):
                data["process"] = {"state": response.data["status"]}
            if verb == "report" and self.compared and failed:
                data["artifacts"] = [artifact(self.params["path"], "report", usable=False)]
            stage = inspect(run, task, evidence)
            if verb in ("show", "report", "verify", "status"):
                require(self.manifest == _stamp(run / "manifest.json"), "manifest changed during command")
            if stage:
                data.update(stage=stage, run_dir=path(run))
            if verb in ("verify", "test", "show") and (not failed or verb != "show"):
                data.update(evidence.get("facts", {}))
            if failed:
                if stage and verb != "report" and "selection" in evidence:
                    data["artifacts"] = [artifact(run / "manifest.json", "record")]
                return data
            if verb == "status":
                schema = fields(task, verb)
                for key in (
                    "done",
                    "remaining",
                    "elapsed_seconds",
                    "current_candidate",
                    "epoch",
                    "trial",
                    "budget_seconds",
                    "last_error",
                ):
                    if key in response.data:
                        validate(schema[key], response.data[key])
                        data[key] = response.data[key]
                if response.data.get("budget_seconds") is None:
                    data.pop("budget_seconds", None)
                if not stage:
                    data.pop("stage", None)
                return data
            require(stage and stage != "selecting", "completed run receipt")
            if verb == "select":
                require(("estimate" in evidence) == bool(self.params.get("estimate_only")), "selection output")
                if "selection" in evidence:
                    require(
                        self.manifest != _stamp(run / "manifest.json")
                        and response.data["selected_method"] == evidence["selection"]["selected_method"],
                        "selection write",
                    )
                else:
                    require(response.data["candidates"] == evidence["estimate"]["candidates"][:6], "estimate write")
                file = "estimate.json" if "estimate" in evidence else "selection.json"
                data["artifacts"] = [artifact(run / file, "result", "written")]
                if file == "selection.json":
                    data["artifacts"].append(artifact(run / "manifest.json", "record", "written"))
            elif verb == "test":
                self._written_test(data, evidence, response.data)
            else:
                data["artifacts"] = [artifact(run / "manifest.json", "record")]
            if verb == "report":
                if file := self.params.get("path"):
                    data["artifacts"].append(artifact(file, "report", "read" if self.compared else "written"))
                else:
                    data["report"] = response.data["report"]
            if verb == "show":
                data["section"] = self.section
                if self.section in ("test", "entities"):
                    if "test" in evidence:
                        data["artifacts"].append(artifact(evidence["test"][0], "result"))
                else:
                    data["artifacts"].append(artifact(run / "selection.json", "result"))
            if task == "forecast":
                self._forecast(response, data, evidence)
            elif verb in ("select", "show", "test"):
                data.update(task_result(response.data, task))
            return data
        except INVALID as error:
            return self._withhold(response, data, evidence, error, failed)

    def _written_test(self, data, evidence, source):
        exploratory = self.params.get("exploratory", False)
        file, result = evidence["exploratory" if exploratory else "test"]
        actual = source.get("test_path") or source["paths"]["test"]
        require(
            file.resolve() == Path(actual) and result["selected_method"] == source["selected_method"], "written attempt"
        )
        data.update(exploratory=exploratory, artifacts=[artifact(file, "result", "written")])

    def _withhold(self, response, data, evidence, error, failed):
        from ai4ts.refusals import refusal

        response.next_steps.clear()
        result = pick(data, ("process", "checks"))
        if failed and (self.compared or self.verb == "select") and "artifacts" in data:
            result["artifacts"] = data["artifacts"]
        warning = False
        if (
            not failed
            and self.verb == "test"
            and self.params.get("exploratory")
            and "exploratory" in evidence
            and "facts" in evidence
        ):
            result.update(run_dir=path(self.run), **evidence["facts"])
            self._written_test(result, evidence, response.data)
            if self.task == "forecast":
                self._forecast(response, result, evidence)
            else:
                result.update(task_result(response.data, self.task))
            warning = True
        if self.verb == "verify" and not failed:
            result["checks"] = [_check("backtest", "findings")]
        if not failed or self.manifest:
            message = f"Run stage withheld because the deciding record could not be verified ({error})."
            for diagnostic in response.diagnostics:
                if diagnostic.get("cause", {}).get("reason") == "ANALYSIS_RECORD_INVALID":
                    diagnostic["message"] += " Run stage withheld because the deciding record could not be verified."
                    return result
            cause = refusal(
                ValueError(message),
                "ANALYSIS_RECORD_INVALID",
                variant="restore",
                details={
                    "path": "manifest.json"
                    if self.manifest
                    else "run.json"
                    if (self.run / "run.json").exists()
                    else "estimate.json",
                    "field": "stage",
                    "check": "binding",
                },
            )
            diag = core.from_error(cause, TOOL, message=message)
            if warning:
                diag["severity"] = diag["cause"]["severity"] = "warning"
            response.diagnostics.append(diag)
        return result
