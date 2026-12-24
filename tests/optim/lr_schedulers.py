"""
Test cases for the learning rate schedulers.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import unittest

import numpy as np
import pytest
import torch

from pypots.imputation import SAITS
from pypots.nn.functional import calc_mae
from pypots.optim import SGD, Adadelta, Adagrad, Adam, AdamW, RMSprop
from pypots.optim.lr_scheduler import (
    ConstantLR,
    ExponentialLR,
    LambdaLR,
    LinearLR,
    MultiplicativeLR,
    MultiStepLR,
    StepLR,
)
from pypots.utils.logging import logger
from tests.global_test_config import DATA, DEVICE
from tests.optim.config import EPOCHS, TEST_SET, TRAIN_SET, VAL_SET


class TestLRSchedulers(unittest.TestCase):
    logger.info("Running tests for learning rate schedulers...")

    # init lambda_lrs
    lambda_lrs = LambdaLR(lr_lambda=lambda epoch: epoch // 30, verbose=True)

    # init multiplicative_lrs
    multiplicative_lrs = MultiplicativeLR(lr_lambda=lambda epoch: 0.95, verbose=True)

    # init step_lrs
    step_lrs = StepLR(step_size=30, gamma=0.1, verbose=True)

    # init multistep_lrs
    multistep_lrs = MultiStepLR(milestones=[30, 80], gamma=0.1, verbose=True)

    # init constant_lrs
    constant_lrs = ConstantLR(factor=0.5, total_iters=4, verbose=True)

    # init linear_lrs
    linear_lrs = LinearLR(start_factor=0.5, total_iters=4, verbose=True)

    # init exponential_lrs
    exponential_lrs = ExponentialLR(gamma=0.9, verbose=True)

    @pytest.mark.xdist_group(name="lrs-lambda")
    def test_0_lambda_lrs(self):
        logger.info("Running tests for Adam + LambdaLRS...")

        adam = Adam(lr=0.001, weight_decay=1e-5, lr_scheduler=self.lambda_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=adam,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")

    @pytest.mark.xdist_group(name="lrs-multiplicative")
    def test_1_multiplicative_lrs(self):
        logger.info("Running tests for Adamw + MultiplicativeLRS...")

        adamw = AdamW(lr=0.001, weight_decay=1e-5, lr_scheduler=self.multiplicative_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=adamw,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")

    @pytest.mark.xdist_group(name="lrs-step")
    def test_2_step_lrs(self):
        logger.info("Running tests for Adadelta + StepLRS...")

        adamw = Adadelta(lr=0.001, lr_scheduler=self.step_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=adamw,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")

    @pytest.mark.xdist_group(name="lrs-multistep")
    def test_3_multistep_lrs(self):
        logger.info("Running tests for Adadelta + MultiStepLRS...")

        adagrad = Adagrad(lr=0.001, lr_scheduler=self.multistep_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=adagrad,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")

    @pytest.mark.xdist_group(name="lrs-constant")
    def test_4_constant_lrs(self):
        logger.info("Running tests for RMSprop + ConstantLRS...")

        # initialize a SAITS model for testing DatasetForMIT and BaseDataset
        rmsprop = RMSprop(lr=0.001, lr_scheduler=self.constant_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=rmsprop,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")

    @pytest.mark.xdist_group(name="lrs-linear")
    def test_5_linear_lrs(self):
        logger.info("Running tests for SGD + MultiStepLRS...")

        sgd = SGD(lr=0.001, lr_scheduler=self.linear_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=sgd,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")

    @pytest.mark.xdist_group(name="lrs-exponential")
    def test_6_exponential_lrs(self):
        logger.info("Running tests for SGD + ExponentialLRS...")

        sgd = SGD(lr=0.001, lr_scheduler=self.exponential_lrs)
        saits = SAITS(
            DATA["n_steps"],
            DATA["n_features"],
            n_layers=1,
            d_model=128,
            d_ffn=64,
            n_heads=2,
            d_k=64,
            d_v=64,
            dropout=0.1,
            optimizer=sgd,
            epochs=EPOCHS,
            device=DEVICE,
        )
        saits.fit(TRAIN_SET, VAL_SET)
        imputed_X = saits.impute(TEST_SET)
        assert not np.isnan(imputed_X).any(), "Output still has missing values after running impute()."
        test_MAE = calc_mae(imputed_X, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"SAITS test_MAE: {test_MAE}")


SCHEDULER_PAIRS = {
    "lambda": (
        lambda: LambdaLR(lr_lambda=lambda epoch: 0.9**epoch),
        lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda epoch: 0.9**epoch),
    ),
    "multiplicative": (
        lambda: MultiplicativeLR(lr_lambda=lambda epoch: 0.95),
        lambda opt: torch.optim.lr_scheduler.MultiplicativeLR(opt, lr_lambda=lambda epoch: 0.95),
    ),
    "step": (
        lambda: StepLR(step_size=2, gamma=0.1),
        lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.1),
    ),
    "multistep": (
        lambda: MultiStepLR(milestones=[2, 5], gamma=0.1),
        lambda opt: torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[2, 5], gamma=0.1),
    ),
    "constant": (
        lambda: ConstantLR(factor=0.5, total_iters=4),
        lambda opt: torch.optim.lr_scheduler.ConstantLR(opt, factor=0.5, total_iters=4),
    ),
    "linear": (
        lambda: LinearLR(start_factor=0.5, total_iters=4),
        lambda opt: torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.5, total_iters=4),
    ),
    "exponential": (
        lambda: ExponentialLR(gamma=0.9),
        lambda opt: torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9),
    ),
}


@pytest.mark.parametrize("name", list(SCHEDULER_PAIRS))
def test_lr_schedule_matches_torch(name):
    """The schedulers are documented to work the same as the torch ones, so every optimization step,
    including the very first one, has to run with the learning rate the torch scheduler would set."""
    make_pypots_scheduler, make_torch_scheduler = SCHEDULER_PAIRS[name]
    n_updates = 8

    def run_updates(get_lr, step):
        lrs = []
        for _ in range(n_updates):
            lrs.append(get_lr())  # the learning rate this update is made with
            step()
        return lrs

    pypots_scheduler = make_pypots_scheduler()
    pypots_sgd = SGD(lr=0.05, lr_scheduler=pypots_scheduler)
    pypots_sgd.init_optimizer(torch.nn.Linear(2, 1).parameters())
    assert pypots_scheduler.get_last_lr() == [pypots_sgd.torch_optimizer.param_groups[0]["lr"]]
    pypots_lrs = run_updates(lambda: pypots_sgd.torch_optimizer.param_groups[0]["lr"], pypots_sgd.step)

    torch_sgd = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.05)
    torch_scheduler = make_torch_scheduler(torch_sgd)

    def torch_step():
        torch_sgd.step()
        torch_scheduler.step()

    torch_lrs = run_updates(lambda: torch_sgd.param_groups[0]["lr"], torch_step)

    np.testing.assert_allclose(pypots_lrs, torch_lrs, rtol=1e-10, atol=0)


def test_lr_scheduler_restarts_with_a_new_optimizer():
    """Initializing a scheduler again, e.g. for another model, starts its schedule over."""
    scheduler = LinearLR(start_factor=0.5, total_iters=4)
    lrs = []
    for _ in range(2):
        sgd = SGD(lr=0.05, lr_scheduler=scheduler)
        sgd.init_optimizer(torch.nn.Linear(2, 1).parameters())
        lrs.append(sgd.torch_optimizer.param_groups[0]["lr"])
        sgd.step()
    assert lrs == [0.025, 0.025]
