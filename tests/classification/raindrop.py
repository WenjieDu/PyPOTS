"""
Test cases for Raindrop classification model.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import unittest

import numpy as np
import pytest
import torch

from pypots.classification import Raindrop
from pypots.nn.functional import calc_binary_classification_metrics
from pypots.utils.logging import logger
from tests.global_test_config import (
    DATA,
    DEVICE,
    EPOCHS,
    GENERAL_H5_TEST_SET_PATH,
    GENERAL_H5_TRAIN_SET_PATH,
    GENERAL_H5_VAL_SET_PATH,
    RESULT_SAVING_DIR_FOR_CLASSIFICATION,
    TEST_SET,
    TRAIN_SET,
    VAL_SET,
    check_tb_and_model_checkpoints_existence,
)


class TestRaindrop(unittest.TestCase):
    logger.info("Running tests for a classification model Raindrop...")

    # set the log and model saving path
    saving_path = os.path.join(RESULT_SAVING_DIR_FOR_CLASSIFICATION, "Raindrop")
    model_save_name = "saved_Raindrop_model.pypots"

    # initialize a Raindrop model
    raindrop = Raindrop(
        DATA["n_steps"],
        DATA["n_features"],
        DATA["n_classes"],
        n_layers=2,
        d_model=DATA["n_features"] * 4,
        n_heads=2,
        d_ffn=32,
        dropout=0.3,
        d_static=0,
        aggregation="mean",
        sensor_wise_mask=False,
        static=False,
        epochs=EPOCHS,
        saving_path=saving_path,
        device=DEVICE,
    )

    @pytest.mark.xdist_group(name="classification-raindrop")
    def test_0_fit(self):
        self.raindrop.fit(TRAIN_SET, VAL_SET)

    @pytest.mark.xdist_group(name="classification-raindrop")
    def test_1_classify(self):
        results = self.raindrop.predict(TEST_SET)
        metrics = calc_binary_classification_metrics(results["classification_proba"], DATA["test_y"])
        logger.info(
            f"Lazy-loading Raindrop ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )
        assert metrics["roc_auc"] >= 0.5, "ROC-AUC < 0.5"

    @pytest.mark.xdist_group(name="classification-raindrop")
    def test_2_parameters(self):
        assert hasattr(self.raindrop, "model") and self.raindrop.model is not None

        assert hasattr(self.raindrop, "optimizer") and self.raindrop.optimizer is not None

        assert hasattr(self.raindrop, "best_loss")
        self.assertNotEqual(self.raindrop.best_loss, float("inf"))

        assert hasattr(self.raindrop, "best_model_dict") and self.raindrop.best_model_dict is not None

    @pytest.mark.xdist_group(name="classification-raindrop")
    def test_3_saving_path(self):
        # whether the root saving dir exists, which should be created by save_log_into_tb_file
        assert os.path.exists(self.saving_path), f"file {self.saving_path} does not exist"

        # check if the tensorboard file and model checkpoints exist
        check_tb_and_model_checkpoints_existence(self.raindrop)

        # save the trained model into file, and check if the path exists
        saved_model_path = os.path.join(self.saving_path, self.model_save_name)
        self.raindrop.save(saved_model_path)

        # test loading the saved model, not necessary, but need to test
        self.raindrop.load(saved_model_path)

    @pytest.mark.xdist_group(name="classification-raindrop")
    def test_4_lazy_loading(self):
        self.raindrop.fit(GENERAL_H5_TRAIN_SET_PATH, GENERAL_H5_VAL_SET_PATH)
        classification_proba = self.raindrop.predict_proba(GENERAL_H5_TEST_SET_PATH)
        classification = self.raindrop.classify(GENERAL_H5_TEST_SET_PATH)
        assert len(classification) == len(classification_proba)
        metrics = calc_binary_classification_metrics(classification_proba, DATA["test_y"])
        logger.info(
            f"Lazy-loading Raindrop ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )
        assert metrics["roc_auc"] >= 0.5, "ROC-AUC < 0.5"

    @pytest.mark.xdist_group(name="classification-raindrop")
    def test_5_sensor_wise_mask(self):
        raindrop = Raindrop(
            DATA["n_steps"],
            DATA["n_features"],
            DATA["n_classes"],
            n_layers=1,
            d_model=DATA["n_features"] * 4,
            n_heads=2,
            d_ffn=32,
            dropout=0,
            sensor_wise_mask=True,
            epochs=1,
            device=DEVICE,
        )
        raindrop.fit(TRAIN_SET, VAL_SET)
        proba = raindrop.predict(TEST_SET)["classification_proba"]
        assert proba.shape == (len(DATA["test_y"]), DATA["n_classes"])
        assert np.isfinite(proba).all()


def test_sensor_wise_mask_averages_the_observed_steps():
    n_samples, n_steps, n_features, d_ob, d_pe = 2, 4, 3, 2, 16
    model = Raindrop(
        n_steps, n_features, 2, 1, n_features * d_ob, 2, 8, 0, sensor_wise_mask=True, device="cpu"
    ).model.eval()
    representation = torch.randn(n_steps, n_samples, n_features * (d_ob + d_pe))
    model.backbone.forward = lambda *args: (representation, torch.zeros(n_samples, n_steps, dtype=torch.bool))
    model.mlp_static = torch.nn.Identity()
    mask = torch.randint(0, 2, (n_samples, n_steps, n_features)).float()
    mask[0, :, 0] = 0  # a sensor without any observation
    mask[1, :, 1] = 1  # a sensor without any missing value
    inputs = {
        "X": torch.zeros(n_samples, n_steps, n_features),
        "missing_mask": mask,
        "static": None,
        "timestamps": None,
        "lengths": torch.full((n_samples,), float(n_steps)),
    }
    pooled = model(inputs)["logits"].view(n_samples, n_features, d_ob + d_pe)
    for sample in range(n_samples):
        for sensor in range(n_features):
            steps = mask[sample, :, sensor].bool()
            values = representation[steps, sample].view(-1, n_features, d_ob + d_pe)[:, sensor]
            torch.testing.assert_close(pooled[sample, sensor], values.sum(0) / (steps.sum() + 1))


if __name__ == "__main__":
    unittest.main()
