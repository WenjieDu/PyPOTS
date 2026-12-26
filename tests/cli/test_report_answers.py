"""The first paragraph of each backtest report answers in words what the tables show in numbers."""

import json

import pytest

from pypots.utils.interval_report import compared


@pytest.mark.parametrize(
    "error,words",
    [(1, "50% smaller than"), (3, "50% larger than"), (2, "about the same as"), (1.999, "about the same as")],
)
def test_errors_are_compared_in_words(error, words):
    assert compared(error, 2) == words


@pytest.mark.parametrize(
    "bootstrap", [{"interval_95": [0.1, 0.4]}, {"interval_95": None, "blocks": 2, "blocks_won": 1}]
)
def test_forecast_answer_promises_certainty_only_with_an_interval(bootstrap):
    from pypots.cli.workflows.backtest_presentation import _answer

    def scored(mae):
        return {"metrics": {"macro_mae": mae}}

    tested = {"selected_method": "Model", "selected": scored(1), "baselines": {"persistence": scored(2)}}
    text = _answer({**tested, "comparison": {"persistence": {"bootstrap": bootstrap}}})
    assert "the error of `Model` is 50% smaller than that." in text
    assert ("how sure" in text) == bool(bootstrap["interval_95"])


def test_imputation_answer_names_the_error_and_the_simple_rules():
    from pypots.imputation.backtest.views import _answer

    def row(method, mae, pooled, status="evaluated"):
        score = {"per_feature": {"flow": {"mae": mae}, "empty": {"mae": None}}, "pooled_standardized_mae": pooled}
        return {"method": method, "status": status, "score": score}

    rows = [row("Model", 1.5, 0.2), row("LOCF", 3, 0.4), {"method": "Lerp", "status": "failed"}]
    text = _answer({"selected_method": "Model", "candidates": rows, "holdout": {"context": "retrospective"}})
    assert "off by 1.5 for flow on average" in text
    assert text.endswith("its error is 50% smaller than that of `LOCF`, which repeats the last value.")
    assert "Over all columns" not in _answer(
        {"selected_method": "LOCF", "candidates": rows[1:], "holdout": {"context": "retrospective"}}
    )


@pytest.mark.parametrize(
    "holdout, source",
    [({"context": "retrospective"}, "series in that period"), ({"context": "causal"}, "training data")],
)
def test_imputation_answer_says_which_values_the_mean_comes_from(holdout, source):
    from pypots.imputation.backtest.views import _answer

    def row(method, error):
        score = {"per_feature": {"flow": {"mae": error}}, "pooled_standardized_mae": error}
        return {"method": method, "status": "evaluated", "score": score}

    text = _answer({"selected_method": "LOCF", "candidates": [row("LOCF", 1), row("Mean", 2)], "holdout": holdout})
    assert text.endswith(f"that of `Mean`, which fills in the average of the {source}.")


@pytest.mark.parametrize(
    "metrics,words",
    [
        (
            {"events": 10, "events_found": 7, "point_precision": 0.7},
            "found 7 of the 10 labelled anomalies, and 70% of the rows it flagged were anomalous.",
        ),
        ({"events": 10, "events_found": 0, "point_precision": 0.0}, "found none of the 10 labelled anomalies."),
        ({"top1_accuracy": 0.25}, "found the labelled anomaly in 25% of the series."),
    ],
)
def test_anomaly_answer_puts_the_chosen_detector_before_the_simple_rule(metrics, words):
    from pypots.anomaly_detection.backtest.views import _answer

    rows = [
        {"method": name, "kind": kind, "metrics": metrics} for name, kind in (("rule", "fit_free"), ("net", "trained"))
    ]
    tested = {"selected_method": "net", "candidates": [*rows, {"method": "other", "kind": "trained"}]}
    assert _answer(tested) == f"In the test period, `net` {words} The simple rule `rule` {words}"


def test_anomaly_answer_says_when_there_is_nothing_to_find():
    from pypots.anomaly_detection.backtest.views import _answer

    row = {"method": "net", "kind": "trained", "metrics": {"events": 0, "events_found": 0, "point_precision": 0.0}}
    assert _answer({"selected_method": "net", "candidates": [row]}).startswith(
        "The test period has no labelled anomaly"
    )


@pytest.mark.parametrize("task,score", [("classification", {"accuracy": 0.9}), ("clustering", {"ari": 0.9})])
def test_sample_answer_leaves_out_other_candidates(task, score):
    from pypots.sample_backtest.views import _answer

    rows = [
        {"method": "other", "status": "evaluated", "score": score},
        {"method": "majority", "baseline": True, "status": "evaluated", "score": score},
        {"method": "net", "status": "evaluated", "score": score},
    ]
    text = _answer({"selected_method": "net", "candidates": rows}, task)
    assert text.startswith("In the test, `net`") and "`majority`" in text and "other" not in text
    assert ("Rand index" in text) is (task == "clustering")


def test_imputation_intervals_name_the_weights_of_the_selection_metric():
    from pypots.utils.interval_report import paired_interval_lines

    settings = {
        "scheme": "shared_time_blocks",
        "block": "2",
        "block_length": 2,
        "block_count": 30,
        "replicates": 9,
        "seed": 1,
    }
    interval = {"interval_95": [-2.0, 1.0], "valid_replicates": 9}
    row = {"macro_mae": interval, "micro_mae": interval, "per_feature": {"load": interval}}
    lines = paired_interval_lines({"bootstrap": settings, "selected_method": "SAITS", "comparison": {"LOCF": row}})
    # Both stay when they are equal: the reader looks for the one that the plan names.
    assert lines[-3:] == [
        "| LOCF | Normalized MAE, equal weight for each series (macro mae) | [-2, 1] | 9 |",
        "| LOCF | Normalized MAE, equal weight for each value (micro mae) | [-2, 1] | 9 |",
        "| LOCF | Normalized MAE (load) | [-2, 1] | 9 |",
    ]


def _report(monkeypatch, tmp_path, module, selection):
    """Render the validation part of a report from a selection that another metric would rank the other way."""
    import importlib

    views = importlib.import_module(module)
    monkeypatch.setattr(views, "read_receipts", lambda *args, **kwargs: (selection, None, {}))
    return views.render_report(tmp_path, validation_only=True)


@pytest.mark.parametrize("metric, wins", [("macro_mae", True), (None, False)])
def test_imputation_report_ranks_by_the_metric_of_the_selection(monkeypatch, tmp_path, metric, wins):
    def row(method, kind, pooled, macro):
        score = {
            "per_feature": {"flow": {"mae": 1.0, "rmse": 1.0}},
            "pooled_standardized_mae": pooled,
            "entity_aggregation": {"macro_mae": macro},
        }
        return {"method": method, "kind": kind, "status": "evaluated", "score": score}

    holdout = {"context": "retrospective", "pattern": "point", "block_length": None, "rate": 0.1, "seed": 1}
    selection = {
        "selected_method": "Model",
        "holdout": holdout,
        "counts": {"held_out": 9, "natural_missing": 0, "padding": 0},
        "candidates": [row("LOCF", "fit_free", 0.2, 0.4), row("Model", "trained", 0.3, 0.1)],
        **({"selection_metric": metric} if metric else {}),
    }
    text = _report(monkeypatch, tmp_path, "pypots.imputation.backtest.views", selection)
    assert ("| 1 | Model | trained | 0.3 | 0.1 |" in text) == wins
    assert ("| 1 | LOCF | fit_free | 0.2 |" in text) != wins
    assert ("No candidate model beat the best baseline" in text) != wins


def test_imputation_answer_compares_by_the_metric_of_the_selection():
    from pypots.imputation.backtest.views import _answer

    def row(method, pooled, macro):
        score = {"per_feature": {"flow": {"mae": 1.0}}, "pooled_standardized_mae": pooled}
        return {"method": method, "status": "evaluated", "score": {**score, "entity_aggregation": {"macro_mae": macro}}}

    tested = {"selected_method": "Model", "candidates": [row("Model", 0.3, 0.1), row("LOCF", 0.2, 0.4)]}
    text = _answer({**tested, "holdout": {"context": "retrospective"}}, "macro_mae")
    assert "By `macro_mae`, the metric of the selection, its error is 75% smaller than that of `LOCF`" in text


@pytest.mark.parametrize(
    "metric, wins, events",
    [("composite_f1", True, 2), ("point_pr_auc", False, 2), ("point_pr_auc", True, 0)],
)
def test_detection_report_judges_the_baseline_by_the_metric_of_the_selection(
    monkeypatch, tmp_path, metric, wins, events
):
    def row(method, kind, area, composite):
        metrics = {"point_pr_auc": area, "point_f1": 0.5, "composite_f1": composite, "threshold": 1.0, "events": events}
        return {
            "method": method,
            "kind": kind,
            "status": "evaluated",
            "metrics": metrics,
            "elapsed_seconds": 1.0,
            "details": {},
        }

    selection = {
        "plan": {"mode": "point", "version": 1, "seed": 1, "threshold_rule": "quantile", "quantile": None},
        "selected_method": "net",
        "selection_metric": metric,
        "candidates": [row("robust-z", "fit_free", 0.9, 0.2), row("net", "trained", 0.6, 0.7)],
    }
    text = _report(monkeypatch, tmp_path, "pypots.anomaly_detection.backtest.views", selection)
    assert ("The best baseline matched or exceeded every fitted and trained candidate on Point PR-AUC." in text) != wins


@pytest.mark.parametrize("metric, wins", [("pr_auc", True), ("macro_f1", False)])
def test_sample_report_judges_the_baseline_by_the_metric_of_the_selection(monkeypatch, tmp_path, metric, wins):
    def row(method, area, f1, **extra):
        score = {"macro_f1": f1, "accuracy": 0.5, "pr_auc": area}
        return {
            "method": method,
            "kind": "trained",
            "status": "evaluated",
            "score": score,
            "elapsed_seconds": 1.0,
            **extra,
        }

    plan = {
        "protocol": "classification",
        "roles": {"train": [0], "val": [1]},
        "split_basis": "entity",
        "seed": 1,
        "stratification": "labels",
        "classes": ["a", "b"],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    selection = {
        "selected_method": "net",
        "selection_metric": metric,
        "candidates": [row("majority", 0.1, 0.5, baseline=True), row("net", 0.8, 0.5), row("broken", None, None)],
        "ineligible_models": {},
    }
    text = _report(monkeypatch, tmp_path, "pypots.sample_backtest.views", selection)
    assert ("No candidate exceeded the baseline on the validation selection metric." in text) != wins


def test_forecast_report_shows_the_metric_of_the_selection():
    from pypots.cli.workflows import backtest_presentation as views

    def scored(macro, micro):
        return {"metrics": {"macro_mae": macro, "macro_rmse": macro, "micro_mae": micro}}

    tested = {
        "selected_method": "Model",
        "selected": scored(3, 1),
        "baselines": {"persistence": scored(2, 2)},
        "comparison": {"persistence": {"bootstrap": {"interval_95": [0.5, 1.5]}}},
    }
    text = views._answer(tested, "micro_mae")
    assert "off by 1 on average (micro MAE: in the units of the data, and every value counts the same)" in text
    assert "the error of `Model` is 50% smaller than that." in text
    assert "The intervals in the last table are for the macro MAE, not for this metric." in text
    rows = views._test_rows(tested, ("micro_mae",))
    assert views.table("test", rows, markdown=True, extra=("micro_mae",)).splitlines()[0].endswith("| Micro MAE |")
