"""
Test cases for Autoformer classification model.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import unittest

import pytest

from pypots.classification import Autoformer
from pypots.nn.functional import calc_binary_classification_metrics
from pypots.optim import Adam
from pypots.utils.logging import logger
from pypots.utils.random import set_random_seed
from tests.global_test_config import (
    DATA,
    DEVICE,
    GENERAL_H5_TEST_SET_PATH,
    GENERAL_H5_TRAIN_SET_PATH,
    GENERAL_H5_VAL_SET_PATH,
    RANDOM_SEED,
    RESULT_SAVING_DIR_FOR_CLASSIFICATION,
    TEST_SET,
    TRAIN_SET,
    VAL_SET,
    check_tb_and_model_checkpoints_existence,
)


class TestAutoformer(unittest.TestCase):
    logger.info("Running tests for a classification model Autoformer...")

    # set the log and model saving path
    saving_path = os.path.join(RESULT_SAVING_DIR_FOR_CLASSIFICATION, "Autoformer")
    model_save_name = "saved_Autoformer_model.pypots"

    # initialize an Adam optimizer
    optimizer = Adam(lr=0.001, weight_decay=1e-5)

    # Two epochs leave Autoformer at chance level, where ROC-AUC >= 0.5 depends on the seed and test order (#982);
    # five epochs reach 0.71-0.83 across seeds. Seed construction and fitting so other tests cannot shift them.
    set_random_seed(RANDOM_SEED)
    # initialize a Autoformer model
    autoformer = Autoformer(
        DATA["n_steps"],
        DATA["n_features"],
        n_classes=DATA["n_classes"],
        n_layers=2,
        d_model=32,
        n_heads=2,
        d_ffn=32,
        factor=3,
        moving_avg_window_size=3,
        dropout=0,
        epochs=5,
        saving_path=saving_path,
        optimizer=optimizer,
        device=DEVICE,
    )

    @pytest.mark.xdist_group(name="classification-autoformer")
    def test_0_fit(self):
        set_random_seed(RANDOM_SEED)
        self.autoformer.fit(TRAIN_SET, VAL_SET)

    @pytest.mark.xdist_group(name="classification-autoformer")
    def test_1_classify(self):
        results = self.autoformer.predict(TEST_SET)
        metrics = calc_binary_classification_metrics(results["classification_proba"], DATA["test_y"])
        logger.info(
            f"Autoformer ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )
        assert metrics["roc_auc"] >= 0.5, "ROC-AUC < 0.5"

    @pytest.mark.xdist_group(name="classification-autoformer")
    def test_2_parameters(self):
        assert hasattr(self.autoformer, "model") and self.autoformer.model is not None

        assert hasattr(self.autoformer, "optimizer") and self.autoformer.optimizer is not None

        assert hasattr(self.autoformer, "best_loss")
        self.assertNotEqual(self.autoformer.best_loss, float("inf"))

        assert hasattr(self.autoformer, "best_model_dict") and self.autoformer.best_model_dict is not None

    @pytest.mark.xdist_group(name="classification-autoformer")
    def test_3_saving_path(self):
        # whether the root saving dir exists, which should be created by save_log_into_tb_file
        assert os.path.exists(self.saving_path), f"file {self.saving_path} does not exist"

        # check if the tensorboard file and model checkpoints exist
        check_tb_and_model_checkpoints_existence(self.autoformer)

        # save the trained model into file, and check if the path exists
        saved_model_path = os.path.join(self.saving_path, self.model_save_name)
        self.autoformer.save(saved_model_path)

        # test loading the saved model, not necessary, but need to test
        self.autoformer.load(saved_model_path)

    @pytest.mark.xdist_group(name="classification-autoformer")
    def test_4_lazy_loading(self):
        self.autoformer.fit(GENERAL_H5_TRAIN_SET_PATH, GENERAL_H5_VAL_SET_PATH)
        classification_proba = self.autoformer.predict_proba(GENERAL_H5_TEST_SET_PATH)
        classification = self.autoformer.classify(GENERAL_H5_TEST_SET_PATH)
        assert len(classification) == len(classification_proba)
        metrics = calc_binary_classification_metrics(classification_proba, DATA["test_y"])
        logger.info(
            f"Lazy-loading Autoformer ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )
        assert metrics["roc_auc"] >= 0.5, "ROC-AUC < 0.5"


if __name__ == "__main__":
    unittest.main()
