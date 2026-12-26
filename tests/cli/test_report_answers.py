"""The first paragraph of each backtest report answers in words what the tables show in numbers."""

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

    wide, narrow = ({"interval_95": [low, 1.0], "valid_replicates": 9} for low in (-2.0, -1.0))
    settings = {
        "scheme": "shared_time_blocks",
        "block": "2",
        "block_length": 2,
        "block_count": 30,
        "replicates": 9,
        "seed": 1,
    }

    def table(macro):
        row = {"macro_mae": macro, "micro_mae": narrow, "per_feature": {"load": narrow}}
        result = {"bootstrap": settings, "selected_method": "SAITS", "comparison": {"LOCF": row}}
        return "\n".join(paired_interval_lines(result))

    assert "| LOCF | Normalized MAE, equal weight for each series (macro mae) | [-2, 1] | 9 |" in table(wide)
    assert "(macro mae)" not in table(narrow)  # a single series has one mean, shown once
    assert "| LOCF | Normalized MAE, equal weight for each value (micro mae) | [-1, 1] | 9 |" in table(narrow)
