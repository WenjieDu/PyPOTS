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

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_6_periodic_recovery(self):
        rng = np.random.default_rng(42)
        n_samples, n_steps, period = 24, 96, 24
        t = np.arange(n_steps, dtype=np.float64)
        base = np.sin(2.0 * np.pi * t / period) + 0.5 * np.cos(4.0 * np.pi * t / period)
        X_ori = np.empty((n_samples, n_steps, 1), dtype=np.float64)
        for i in range(n_samples):
            X_ori[i, :, 0] = np.roll(base, int(i % period)) + rng.normal(0.0, 0.05, size=n_steps)

        X_obs = X_ori.copy()
        mask = np.zeros_like(X_ori, dtype=bool)
        for i in range(n_samples):
            start = int(rng.integers(12, n_steps - 18))
            mask[i, start : start + 6, 0] = True
        X_obs[mask] = np.nan

        model = PMSI(max_periods=2, max_evals=30, seed=42, device=DEVICE)
        model.fit({"X": X_obs})
        selected_periods = model.model.feature_params_[0]["periods"]
        assert any(abs(p - float(period)) <= 1.0 for p in selected_periods), (
            f"Expected period ~{period} to be selected, got {selected_periods}"
        )

        imputed = model.impute({"X": X_obs})
        pmsi_mse = calc_mse(imputed, X_ori, mask.astype(np.float64))
        mean_fill = np.full_like(X_ori, float(np.nanmean(X_obs)))
        mean_mse = calc_mse(mean_fill, X_ori, mask.astype(np.float64))
        assert pmsi_mse < mean_mse, f"Expected PMSI MSE ({pmsi_mse:.4f}) < mean MSE ({mean_mse:.4f})"

    @pytest.mark.xdist_group(name="imputation-pmsi")
    def test_7_boundary_crosses_day_and_paths_agree(self):
        from pypots.imputation.pmsi.core import _convolve_batch

        # 2-day hourly series (T=48): 23:00 of day 1 (idx 23) is missing; 00:00 of day 2 (idx 24) is 10.0.
        # Out-of-bounds shifts reflect only at [0, 47], so idx 23 must receive weight from idx 24.
        arr = np.zeros((1, 48), dtype=np.float64)
        arr[0, 23] = np.nan
        arr[0, 24] = 10.0
        out = _convolve_batch(arr, periods=(24.0,), stddevs=(1.0, 1.0), kernel_size=3, boundary="reflect")
        assert out[0, 23] > 0.0, f"Expected idx 23 to borrow from idx 24 across the day boundary, got {out[0, 23]}"

        # Nested integer periods and non-nested near-equal periods must produce identical results.
        rng = np.random.default_rng(7)
        x = rng.normal(size=(4, 32))
        x[0, [5, 7, 15, 16, 23]] = np.nan
        out_nested = _convolve_batch(x, periods=(4.0, 8.0), stddevs=(0.8, 1.0, 1.2), kernel_size=5, boundary="reflect")
        out_nonnested = _convolve_batch(
            x, periods=(4.0, 8.0001), stddevs=(0.8, 1.0, 1.2), kernel_size=5, boundary="reflect"
        )
        assert np.allclose(out_nested, out_nonnested, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
