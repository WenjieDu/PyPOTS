"""Tests for the Python HPO API."""

# License: BSD-3-Clause

import json
import pickle
import signal
from dataclasses import asdict
from time import monotonic, sleep

import numpy as np
import optuna
import pytest

import pypots
from pypots import hpo
from pypots.data.saving import save_dict_into_h5
from pypots.imputation import SAITS


@pytest.fixture
def tuning_data():
    x_ori = np.random.default_rng(7).normal(size=(8, 4, 2)).astype(np.float32)
    x = x_ori.copy()
    x[:, 0, 0] = np.nan
    return {"X": x[:4]}, {"X": x[4:], "X_ori": x_ori[4:]}


@pytest.mark.parametrize("use_h5", [False, True])
def test_optimize_saits(tuning_data, use_h5, tmp_path):
    train_set, val_set = tuning_data
    if use_h5:
        save_dict_into_h5(train_set, str(tmp_path / "train.h5"))
        save_dict_into_h5(val_set, str(tmp_path / "val.h5"))
        train_set, val_set = tmp_path / "train.h5", tmp_path / "val.h5"

    result = hpo.optimize(
        "SAITS" if use_h5 else SAITS,
        task="imputation",
        train_set=train_set,
        val_set=val_set,
        search_space={
            "n_layers": {"type": "categorical", "choices": [1, 2]},
            "lr": {"type": "categorical", "choices": [0.001]},
        },
        fixed_params={
            "n_steps": 4,
            "n_features": 2,
            "n_heads": 1,
            "d_k": 4,
            "d_v": 4,
            "d_model": 4,
            "d_ffn": 8,
            "epochs": 2,
        },
        sampler="Grid",
        n_trials=2,
        max_epochs=1,
        refit=True,
        seed=7,
    )

    assert isinstance(result, hpo.HPOResult)
    assert not hasattr(pypots, "tune")
    assert isinstance(result.model, SAITS)
    assert result.model.epochs == 1
    assert result.model.optuna_trial is None
    assert result.model.optimizer.lr == result.best_params["lr"]
    assert not result.timed_out
    assert len(result.trials) == 2
    assert {trial.params["n_layers"] for trial in result.trials} == {1, 2}
    assert all(trial.status == "COMPLETE" and trial.duration >= 0 for trial in result.trials)
    best = min(result.trials, key=lambda trial: trial.metric)
    assert best.number == result.best_trial_number
    assert best.params == result.best_params
    assert best.metric == result.best_metric


def test_decision_parameters_can_be_searched(tuning_data):
    """Decision labels in docstrings are guidance; any constructor parameter may be searched on request."""
    train_set, val_set = tuning_data
    result = hpo.optimize(
        SAITS,
        task="imputation",
        train_set=train_set,
        val_set=val_set,
        search_space={"diagonal_attention_mask": {"type": "categorical", "choices": [False, True]}},
        fixed_params={
            "n_steps": 4,
            "n_features": 2,
            "n_layers": 1,
            "n_heads": 1,
            "d_k": 4,
            "d_v": 4,
            "d_model": 4,
            "d_ffn": 8,
            "epochs": 1,
        },
        sampler="Grid",
        n_trials=2,
        seed=7,
    )
    assert "Decision parameter:" in SAITS.__doc__
    assert {trial.params["diagonal_attention_mask"] for trial in result.trials} == {False, True}
    assert all(trial.status == "COMPLETE" for trial in result.trials)


@pytest.mark.parametrize("sampler", ["TPE", "Random", "CmaEs", "Grid"])
def test_seed_makes_search_reproducible(tuning_data, sampler):
    if sampler == "CmaEs":
        pytest.importorskip("cmaes")

    class Model:
        def __init__(self, width, dropout):
            self.best_loss = abs(width - 20) + dropout

        def fit(self, train_set, val_set):
            pass

    if sampler == "Grid":
        search_space = {
            "width": {"type": "categorical", "choices": list(range(8, 40))},
            "dropout": {"type": "categorical", "choices": [0.0, 0.1, 0.2]},
        }
    else:
        search_space = {
            "width": {"type": "int", "low": 1, "high": 1000},
            "dropout": {"type": "float", "low": 0.0, "high": 0.5},
        }

    def sampled_params(seed):
        result = hpo.optimize(
            Model,
            task="imputation",
            train_set=tuning_data[0],
            val_set=tuning_data[1],
            search_space=search_space,
            sampler=sampler,
            n_trials=15,
            seed=seed,
        )
        return [trial.params for trial in result.trials]

    first = sampled_params(7)
    assert sampled_params(7) == first
    assert sampled_params(8) != first


def test_result_serialization_without_refit(tuning_data):
    class Model:
        def __init__(self, width):
            self.width = width

        def fit(self, train_set, val_set):
            self.best_loss = float(self.width)

    result = hpo.optimize(
        Model,
        task="imputation",
        train_set=tuning_data[0],
        val_set=tuning_data[1],
        search_space={"width": {"type": "categorical", "choices": [2]}},
        n_trials=1,
        refit=False,
    )
    study = result.study
    assert study is not None
    exported = json.loads(json.dumps(asdict(result)))
    assert "study" not in exported
    assert exported["best_params"] == {"width": 2}
    restored = pickle.loads(pickle.dumps(result))
    assert restored == result
    assert restored.study is None
    assert result.study is study


@pytest.mark.parametrize(
    ("percentile", "status"), [(0, "PRUNED"), (25.0, "PRUNED"), (75.0, "COMPLETE"), (100, "COMPLETE")]
)
def test_percentile_pruner(tuning_data, percentile, status):
    class Model:
        def __init__(self, width, optuna_trial):
            self.trial = optuna_trial

        def fit(self, train_set, val_set):
            # The third value lies between the 25th and 75th percentiles of the first two.
            self.best_loss = [1.0, 5.0, 3.0][self.trial.number]
            self.trial.report(self.best_loss, step=0)
            if self.trial.should_prune():
                raise optuna.TrialPruned()

    config = {"name": "PercentilePruner", "percentile": percentile, "n_startup_trials": 2}
    result = hpo.optimize(
        Model,
        task="imputation",
        train_set=tuning_data[0],
        val_set=tuning_data[1],
        search_space={"width": {"type": "categorical", "choices": [2]}},
        pruner=config,
        n_trials=3,
    )
    assert [trial.status for trial in result.trials] == ["COMPLETE", "COMPLETE", status]
    assert config["name"] == "PercentilePruner"


@pytest.mark.parametrize("percentile", [None, True, "25", -1, 101, float("nan")])
def test_invalid_percentile(percentile):
    with pytest.raises(ValueError, match="percentile"):
        hpo._create_pruner({"name": "PercentilePruner", "percentile": percentile})


def test_pruner_names():
    assert isinstance(hpo._create_pruner("NopPruner"), optuna.pruners.NopPruner)
    with pytest.raises(ValueError, match="percentile"):
        hpo._create_pruner("PercentilePruner")
    with pytest.raises(ValueError, match="Unknown pruner"):
        hpo._create_pruner({"name": "UnknownPruner"})


def test_unknown_constructor_parameter(tuning_data):
    with pytest.raises(ValueError, match=r"not accepted by SAITS.__init__.*fake_parameter"):
        hpo.optimize(
            "SAITS",
            task="imputation",
            train_set=tuning_data[0],
            val_set=tuning_data[1],
            search_space={"fake_parameter": {"type": "int", "low": 1, "high": 2}},
        )


@pytest.mark.parametrize("timeout", [None, 30])
def test_model_training_time_limit(tuning_data, timeout):
    limits = []

    class Model:
        def __init__(self, epochs, training_time_limit=None):
            self.epochs = epochs
            self.training_time_limit = training_time_limit

        def fit(self, train_set, val_set):
            limits.append(self.training_time_limit)
            self.best_loss = 1.0

    result = hpo.optimize(
        Model,
        task="imputation",
        train_set=tuning_data[0],
        val_set=tuning_data[1],
        search_space={"epochs": {"type": "categorical", "choices": [7]}},
        fixed_params={"training_time_limit": 300},
        n_trials=1,
        timeout=timeout,
        max_epochs=2,
        refit=True,
    )

    assert result.model.epochs == 2
    assert len(limits) == 2
    if timeout is None:
        assert limits == [300, 300]
    else:
        # The clock of Windows may not have moved yet.
        assert all(0 < limit <= timeout for limit in limits)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="requires a POSIX interval timer")
@pytest.mark.parametrize(("n_trials", "expected_states"), [(4, ["COMPLETE", "PRUNED"]), (1, ["COMPLETE"])])
def test_timeout_interrupts_current_fit(tuning_data, n_trials, expected_states):
    class SlowModel:
        fits = 0

        def __init__(self, score):
            self.best_loss = score

        def fit(self, train_set, val_set):
            type(self).fits += 1
            if type(self).fits > 1:
                sleep(3)

    previous_handler = signal.getsignal(signal.SIGALRM)
    started = monotonic()
    result = hpo.optimize(
        SlowModel,
        task="imputation",
        train_set=tuning_data[0],
        val_set=tuning_data[1],
        search_space={"score": {"type": "int", "low": 1, "high": 3}},
        n_trials=n_trials,
        timeout=0.5,
        refit=True,
    )

    assert monotonic() - started < 2
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    assert result.timed_out
    assert SlowModel.fits == 2
    assert [trial.status for trial in result.trials] == expected_states
    assert result.best_metric == result.trials[0].metric
    assert result.model is None


@pytest.mark.parametrize("space_option", [{}, {"search_space": {}}, {"search_space": None}])
def test_optimize_requires_a_nonempty_search_space(tuning_data, space_option):
    train_set, val_set = tuning_data
    with pytest.raises(AssertionError, match=r"non-empty 'search_space'.*hyperparameter_tuning\.html"):
        hpo.optimize("SAITS", task="imputation", train_set=train_set, val_set=val_set, **space_option)
