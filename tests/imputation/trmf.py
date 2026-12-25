"""
Test cases for TRMF imputation model.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os.path
import unittest

import numpy as np
import pytest
import torch

from pypots.imputation import TRMF
from pypots.nn.functional import calc_mse
from pypots.utils.checkpoint import load_checkpoint, save_checkpoint
from pypots.utils.logging import logger
from pypots.utils.visual.data import plot_data, plot_missingness
from tests.global_test_config import (
    DATA,
    GENERAL_H5_TRAIN_SET_PATH,
    RESULT_SAVING_DIR_FOR_IMPUTATION,
    TEST_SET,
    TRAIN_SET,
    check_tb_and_model_checkpoints_existence,
)


class TestTRMF(unittest.TestCase):
    logger.info("Running tests for an imputation model TRMF...")

    # set the log and model saving path
    saving_path = os.path.join(RESULT_SAVING_DIR_FOR_IMPUTATION, "TRMF")
    model_save_name = "saved_trmf_model.pypots"

    # initialize a TRMF model
    trmf = TRMF(
        (1, 5),
        K=8,
        lambda_f=1,
        lambda_x=1,
        lambda_w=1,
        alpha=1,
        eta=1000,
        max_iter=1000,
        saving_path=saving_path,
    )

    @pytest.mark.xdist_group(name="imputation-trmf")
    def test_0_fit(self):
        self.trmf.fit(TRAIN_SET)

    @pytest.mark.xdist_group(name="imputation-trmf")
    def test_1_impute(self):
        imputation_results = self.trmf.predict(TRAIN_SET, return_latent_vars=True)
        assert not np.isnan(imputation_results["imputation"]).any(), (
            "Output still has missing values after running impute()."
        )

        test_MSE = calc_mse(
            imputation_results["imputation"],
            DATA["train_X_ori"],
            np.isnan(DATA["train_X"]) ^ np.isnan(DATA["train_X_ori"]),
        )
        logger.info(f"TRMF test_MSE: {test_MSE}")

        # plot the missingness and imputed data
        plot_missingness(~np.isnan(TEST_SET["X"]), 0, imputation_results["imputation"].shape[1])
        plot_data(TEST_SET["X"], TEST_SET["X_ori"], imputation_results["imputation"])

    @pytest.mark.xdist_group(name="imputation-trmf")
    def test_2_parameters(self):
        assert hasattr(self.trmf, "model") and self.trmf.model is not None

    @pytest.mark.xdist_group(name="imputation-trmf")
    def test_3_saving_path(self):
        # whether the root saving dir exists, which should be created by save_log_into_tb_file
        assert os.path.exists(self.saving_path), f"file {self.saving_path} does not exist"

        # check if the tensorboard file and model checkpoints exist
        check_tb_and_model_checkpoints_existence(self.trmf)

        # save the trained model into file, and check if the path exists
        saved_model_path = os.path.join(self.saving_path, self.model_save_name)
        self.trmf.save(saved_model_path)

        # test loading the saved model, not necessary, but need to test
        self.trmf.load(saved_model_path)

    @pytest.mark.xdist_group(name="imputation-trmf")
    def test_4_lazy_loading(self):
        self.trmf.fit(GENERAL_H5_TRAIN_SET_PATH)
        imputation_results = self.trmf.predict(GENERAL_H5_TRAIN_SET_PATH)
        assert not np.isnan(imputation_results["imputation"]).any(), (
            "Output still has missing values after running impute()."
        )

        test_MSE = calc_mse(
            imputation_results["imputation"],
            DATA["train_X_ori"],
            np.isnan(DATA["train_X"]) ^ np.isnan(DATA["train_X_ori"]),
        )
        logger.info(f"Lazy-loading TRMF test_MSE: {test_MSE}")

    @pytest.mark.xdist_group(name="imputation-trmf")
    def test_5_list_input(self):
        X = np.random.randn(4, 12, 3)
        X[0, 0, 0] = np.nan
        data = {"X": X.tolist()}
        trmf = TRMF((1, 2), K=2, lambda_f=1, lambda_x=1, lambda_w=1, alpha=1, eta=1, max_iter=5)
        trmf.fit(data)
        assert trmf.impute(data).shape == X.shape


def _trmf():
    return TRMF((1, 3), 2, 0.1, 1, 0.1, 0.1, 0.1, max_iter=20, verbose=False)


def test_trmf_restores_factors_for_new_lengths(tmp_path):
    x = np.random.default_rng(0).normal(size=(6, 5, 3))
    x[:, 2, 1] = np.nan
    model = _trmf()
    model.fit({"X": x})
    expected = [model.impute({"X": part}) for part in (x, x[:2])]
    assert all(np.isfinite(result).all() for result in expected)
    path = tmp_path / "fitted.pypots"
    model.save(path)
    state = load_checkpoint(path)["model_state_dict"]
    assert set(state) == {"F", "W", "lags"}
    assert state["F"].dtype == state["W"].dtype == torch.float64
    torch.testing.assert_close(state["lags"], torch.tensor([1, 3]))

    restored = _trmf()
    for fitted in (False, True):
        if fitted:
            restored.fit({"X": x + 1})
        restored.load(path)
        backbone = restored.model.backbone
        assert backbone.X is backbone.Y is backbone.mask is None
        for part, result in zip((x, x[:2]), expected):
            np.testing.assert_array_equal(restored.impute({"X": part}), result)
        np.testing.assert_array_equal(backbone.F, model.model.backbone.F)
        np.testing.assert_array_equal(backbone.W, model.model.backbone.W)
    with pytest.raises(ValueError, match="same variables"):
        restored.impute({"X": x[:, :, :2]})


def test_trmf_refuses_unfitted_save(tmp_path):
    path = tmp_path / "unfitted.pypots"
    model = _trmf()
    model.impute({"X": np.ones((2, 5, 3))})  # Unfitted prediction can factorize its input.
    with pytest.raises(RuntimeError, match="fit again"):
        model.save(path)
    assert not path.exists()


@pytest.mark.parametrize("fault", ["empty", "shape", "nonfinite", "lags", "dtype"])
def test_trmf_rejects_invalid_state_before_replacing_factors(tmp_path, fault):
    model = _trmf()
    model.fit({"X": np.ones((2, 5, 3))})
    backbone = model.model.backbone
    original = (backbone.F, backbone.W, backbone.X, backbone.Y, backbone.mask)
    state = {
        "F": torch.ones(3, 2, dtype=torch.float64),
        "W": torch.ones(2, 2, dtype=torch.float64),
        "lags": torch.tensor([1, 3]),
    }
    if fault == "empty":
        state.clear()
    elif fault == "shape":
        state["W"] = state["W"][:, :1]
    elif fault == "nonfinite":
        state["W"][1, 1] = torch.nan
    elif fault == "lags":
        state["lags"] = state["lags"].flip(0)
    else:
        state["F"] = state["F"].float()
    path = tmp_path / "invalid.pypots"
    save_checkpoint(path, {"model_state_dict": state})
    with pytest.raises(ValueError, match="fit again" if fault == "empty" else "TRMF"):
        model.load(path)
    assert all(
        old is current
        for old, current in zip(original, (backbone.F, backbone.W, backbone.X, backbone.Y, backbone.mask))
    )


if __name__ == "__main__":
    unittest.main()
