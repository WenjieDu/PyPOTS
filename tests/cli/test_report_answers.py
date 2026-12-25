"""The first paragraph of each backtest report answers in words what the tables show in numbers."""

import pytest

from pypots.utils.interval_report import compared


@pytest.mark.parametrize(
    "error,words",
    [(1, "50% smaller than"), (3, "50% larger than"), (2, "about the same as"), (1.999, "about the same as")],
)
def test_errors_are_compared_in_words(error, words):
    assert compared(error, 2) == words


def test_imputation_answer_names_the_error_and_the_simple_rules():
    from pypots.imputation.backtest.views import _answer

    def row(method, mae, pooled, status="evaluated"):
        score = {"per_feature": {"flow": {"mae": mae}, "empty": {"mae": None}}, "pooled_standardized_mae": pooled}
        return {"method": method, "status": status, "score": score}

    rows = [row("Model", 1.5, 0.2), row("LOCF", 3, 0.4), {"method": "Lerp", "status": "failed"}]
    text = _answer({"selected_method": "Model", "candidates": rows})
    assert "off by 1.5 for flow on average" in text
    assert text.endswith("its error is 50% smaller than that of `LOCF`, which repeats the last value.")
    assert "Over all columns" not in _answer({"selected_method": "LOCF", "candidates": rows[1:]})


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
