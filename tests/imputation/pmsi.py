"""
Test cases for PMSI imputation model in PyPOTS.
"""

# Created by Edan Shahmoon and PMSI Contributors
# License: BSD-3-Clause

import os
import unittest

import numpy as np
import pytest
from pypots.imputation import PMSI
from pypots.nn.functional import calc_mse
from pypots.utils.logging import logger

from tests.global_test_config import (
    DATA,
    DEVICE,
    GENERAL_H5_TEST_SET_PATH,
    GENERAL_H5_TRAIN_SET_PATH,
    GENERAL_H5_VAL_SET_PATH,
    RESULT_SAVING_DIR_FOR_IMPUTATION,
    TEST_SET,
    TRAIN_SET,
    VAL_SET,
)


class TestPMSI(unittest.TestCase):
    logger.info("Running tests for an imputation model PMSI...")

    saving_path = os.path.join(RESULT_SAVING_DIR_FOR_IMPUTATION, "PMSI")
    model_save_name = "saved_pmsi_model.pypots"

    pmsi = PMSI(
        max_evals=20,
        saving_path=saving_path,
        device=DEVICE,
    )

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_0_fit(self):
        self.pmsi.fit(TRAIN_SET, VAL_SET)

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_1_impute(self):
        imputation_results = self.pmsi.predict(TEST_SET)
        assert not np.isnan(imputation_results["imputation"]).any(), "Output still has missing values after imputation."
        test_mse = calc_mse(
            imputation_results["imputation"],
            DATA["test_X_ori"],
            DATA["test_X_indicating_mask"],
        )
        logger.info(f"PMSI test_MSE: {test_mse}")

        imputed_arr = self.pmsi.impute(TEST_SET)
        assert imputed_arr.shape == TEST_SET["X"].shape
        assert not np.isnan(imputed_arr).any()

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_2_parameters(self):
        assert hasattr(self.pmsi, "model") and self.pmsi.model is not None
        assert self.pmsi.model.is_fitted_
        assert len(self.pmsi.model.feature_params_) == DATA["n_features"]

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_3_saving_path(self):
        assert os.path.exists(self.saving_path)
        saved_model_path = os.path.join(self.saving_path, self.model_save_name)
        self.pmsi.save(saved_model_path, overwrite=True)

        fresh_pmsi = PMSI(max_evals=20, device=DEVICE)
        fresh_pmsi.load(saved_model_path)
        reloaded_out = fresh_pmsi.impute(TEST_SET)
        assert np.allclose(reloaded_out, self.pmsi.impute(TEST_SET))

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_4_lazy_loading(self):
        self.pmsi.fit(GENERAL_H5_TRAIN_SET_PATH, GENERAL_H5_VAL_SET_PATH)
        imputation_results = self.pmsi.predict(GENERAL_H5_TEST_SET_PATH)
        assert not np.isnan(imputation_results["imputation"]).any(), (
            "Output still has missing values with lazy loading."
        )

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_5_defaults_and_extensions_checkpoint(self):
        assert self.pmsi.detrend_mode == "none"
        assert self.pmsi.cross_feature == "none"

        ext_pmsi = PMSI(
            detrend_mode="residual",
            cross_feature="ridge",
            max_evals=10,
            saving_path=self.saving_path,
            device=DEVICE,
        )
        ext_pmsi.fit(TRAIN_SET, VAL_SET)
        ext_path = os.path.join(self.saving_path, "saved_pmsi_ext.pypots")
        ext_pmsi.save(ext_path, overwrite=True)

        reloaded = PMSI(detrend_mode="residual", cross_feature="ridge", max_evals=10, device=DEVICE)
        reloaded.load(ext_path)
        assert np.allclose(reloaded.impute(TEST_SET), ext_pmsi.impute(TEST_SET))


if __name__ == "__main__":
    unittest.main()
