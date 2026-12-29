"""
Test cases for model-scoped verbosity of PyPOTS logging.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import logging

import numpy as np
import pytest

from pypots.forecasting import DLinear
from pypots.utils.logging import logger, quiet_logging, silent_logging


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, level=logging.INFO):
        return [r.getMessage() for r in self.records if r.levelno == level]


@pytest.fixture
def records():
    handler = _Records()
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)


def _data(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "X": rng.normal(size=(16, 12, 2)).astype("float32"),
        "X_pred": rng.normal(size=(16, 4, 2)).astype("float32"),
    }


def _model(verbose):
    return DLinear(
        n_steps=12,
        n_features=2,
        n_pred_steps=4,
        n_pred_features=2,
        moving_avg_window_size=3,
        individual=True,
        epochs=2,
        batch_size=8,
        device="cpu",
        verbose=verbose,
    )


def test_quiet_model_does_not_silence_later_models(records):
    level = logger.level
    quiet = _model(verbose=False)
    quiet.fit(_data(), _data(1))
    quiet.predict(_data(2))
    assert not any("Epoch" in m for m in records.messages())
    assert logger.level == level  # the shared logger level is never changed

    loud = _model(verbose=True)
    loud.fit(_data(), _data(1))
    assert any(m.startswith("Epoch 001") for m in records.messages())


def test_quiet_model_still_reports_warnings(records):
    _model(verbose=False)  # no saving_path: warns that nothing will be saved
    assert any("saving_path not given" in m for m in records.messages(logging.WARNING))


def test_innermost_quiet_context_wins(records):
    with quiet_logging(True):
        logger.info("hidden")
        with quiet_logging(False):
            logger.info("shown")
    logger.info("after")
    assert records.messages() == ["shown", "after"]


def test_models_that_are_only_checked_say_nothing(records):
    with silent_logging():
        _model(verbose=True)  # its own scope must not turn the messages on again
        logger.error("still shown")
    logger.info("after")
    assert records.messages() == ["after"]
    assert records.messages(logging.WARNING) == [] and records.messages(logging.ERROR) == ["still shown"]
