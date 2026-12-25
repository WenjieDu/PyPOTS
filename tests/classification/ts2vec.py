"""
Test cases for TS2Vec classification model.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import unittest

import numpy as np
import pytest
import torch

from pypots.classification import TS2Vec
from pypots.nn.functional import calc_binary_classification_metrics
from pypots.optim import Adam
from pypots.utils.checkpoint import checkpoint_tensor_shapes, load_checkpoint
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


class TestTS2Vec(unittest.TestCase):
    logger.info("Running tests for a classification model TS2Vec...")

    # set the log and model saving path
    saving_path = os.path.join(RESULT_SAVING_DIR_FOR_CLASSIFICATION, "TS2Vec")
    model_save_name = "saved_TS2Vec_model.pypots"

    # initialize an Adam optimizer
    optimizer = Adam(lr=0.001, weight_decay=1e-5)

    d_vectorization = 2

    # initialize a TS2Vec model
    ts2vec = TS2Vec(
        DATA["n_steps"],
        DATA["n_features"],
        n_classes=DATA["n_classes"],
        n_output_dims=d_vectorization,
        d_hidden=64,
        n_layers=2,
        epochs=5,
        saving_path=saving_path,
        optimizer=optimizer,
        device=DEVICE,
    )

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_0_fit(self):
        self.ts2vec.fit(TRAIN_SET, VAL_SET)

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_1_classify(self):
        results = self.ts2vec.predict(TEST_SET, classifier_type="svm")
        metrics = calc_binary_classification_metrics(results["classification_proba"], DATA["test_y"])
        logger.info(
            f"TS2Vec+svm ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )

        results = self.ts2vec.predict(TEST_SET, classifier_type="knn")
        metrics = calc_binary_classification_metrics(results["classification_proba"], DATA["test_y"])
        logger.info(
            f"TS2Vec+knn ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )

        _ = self.ts2vec.predict(TEST_SET, classifier_type="linear_regression")
        results = self.ts2vec.predict(TEST_SET, classifier_type="lr")
        metrics = calc_binary_classification_metrics(results["classification_proba"], DATA["test_y"])
        logger.info(
            f"TS2Vec+lr ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )

        assert metrics["roc_auc"] >= 0.5, "ROC-AUC < 0.5"

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_2_parameters(self):
        assert hasattr(self.ts2vec, "model") and self.ts2vec.model is not None

        assert hasattr(self.ts2vec, "optimizer") and self.ts2vec.optimizer is not None

        assert hasattr(self.ts2vec, "best_loss")
        self.assertNotEqual(self.ts2vec.best_loss, float("inf"))

        assert hasattr(self.ts2vec, "best_model_dict") and self.ts2vec.best_model_dict is not None

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_3_saving_path(self):
        # whether the root saving dir exists, which should be created by save_log_into_tb_file
        assert os.path.exists(self.saving_path), f"file {self.saving_path} does not exist"

        # check if the tensorboard file and model checkpoints exist
        check_tb_and_model_checkpoints_existence(self.ts2vec)

        # save the trained model into file, and check if the path exists
        saved_model_path = os.path.join(self.saving_path, self.model_save_name)
        self.ts2vec.save(saved_model_path)

        # test loading the saved model, not necessary, but need to test
        self.ts2vec.load(saved_model_path)

        # a new instance classifies as the fitted one does, and an untrained one says what is missing
        def small():
            return TS2Vec(DATA["n_steps"], DATA["n_features"], 2, n_output_dims=8, d_hidden=8, n_layers=1, epochs=1)

        fitted, restored = small(), small()
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            restored.predict(TEST_SET)
        fitted.fit(TRAIN_SET)
        path = os.path.join(self.saving_path, "small_ts2vec.pypots")
        fitted.save(path, overwrite=True)
        restored.load(path)
        np.testing.assert_allclose(
            restored.predict(TEST_SET)["classification_proba"], fitted.predict(TEST_SET)["classification_proba"]
        )

        # A fresh instance loaded from the checkpoint must also be able to
        # predict: predict() fits the downstream classifier on the training
        # representations, so they have to be restored from the checkpoint.
        # Loading into the same instance (above) would not catch their absence.
        expected = self.ts2vec.predict(TEST_SET, classifier_type="svm")["classification"]
        restored = TS2Vec(
            DATA["n_steps"],
            DATA["n_features"],
            n_classes=DATA["n_classes"],
            n_output_dims=self.d_vectorization,
            d_hidden=64,
            n_layers=2,
            epochs=5,
            device=DEVICE,
        )
        restored.load(saved_model_path)
        assert restored.train_reprs is not None
        assert restored.train_labels is not None
        actual = restored.predict(TEST_SET, classifier_type="svm")["classification"]
        assert (actual == expected).all()

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_4_lazy_loading(self):
        self.ts2vec.fit(GENERAL_H5_TRAIN_SET_PATH, GENERAL_H5_VAL_SET_PATH)
        classification_proba = self.ts2vec.predict_proba(GENERAL_H5_TEST_SET_PATH)
        classification = self.ts2vec.classify(GENERAL_H5_TEST_SET_PATH)
        assert len(classification) == len(classification_proba)
        metrics = calc_binary_classification_metrics(classification_proba, DATA["test_y"])
        logger.info(
            f"Lazy-loading TS2Vec ROC_AUC: {metrics['roc_auc']}, "
            f"PR_AUC: {metrics['pr_auc']}, "
            f"F1: {metrics['f1']}, "
            f"Precision: {metrics['precision']}, "
            f"Recall: {metrics['recall']}"
        )
        assert metrics["roc_auc"] >= 0.5, "ROC-AUC < 0.5"

    @staticmethod
    def _checkpoint_files(root):
        return {
            os.path.join(dirpath, name)
            for dirpath, _, names in os.walk(root)
            for name in names
            if name.endswith(".pypots")
        }

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_5_load_without_representations_clears_them(self):
        # A file without stored representations must not leave the previous model's representations in place:
        # predict() would fit the downstream classifier on them while using the loaded encoder, and return wrong
        # classes without a warning.
        fitted = TS2Vec(
            DATA["n_steps"],
            DATA["n_features"],
            n_classes=DATA["n_classes"],
            n_output_dims=self.d_vectorization,
            d_hidden=64,
            n_layers=2,
            epochs=EPOCHS,
            device=DEVICE,
        )
        fitted.fit(TRAIN_SET)
        assert fitted.train_reprs is not None
        assert fitted.train_labels is not None

        # stored representations are no weights of the network
        path_with_reprs = os.path.join(self.saving_path, "saved_TS2Vec_model_with_reprs.pypots")
        fitted.save(path_with_reprs, overwrite=True)
        assert set(checkpoint_tensor_shapes(path_with_reprs)) == set(fitted.model.state_dict())

        # a legacy file that holds the whole network has none
        path_legacy = os.path.join(self.saving_path, "legacy_TS2Vec_module.pypots")
        torch.save(fitted.model, path_legacy)
        fitted.load(path_legacy, trusted_legacy=True)
        assert fitted.train_reprs is None
        assert fitted.train_labels is None
        fitted.load(path_with_reprs)
        assert fitted.train_reprs is not None

        # an unfitted model is saved without representations
        path_without_reprs = os.path.join(self.saving_path, "saved_TS2Vec_model_without_reprs.pypots")
        TS2Vec(
            DATA["n_steps"],
            DATA["n_features"],
            n_classes=DATA["n_classes"],
            n_output_dims=self.d_vectorization,
            d_hidden=64,
            n_layers=2,
            epochs=EPOCHS,
            device=DEVICE,
        ).save(path_without_reprs)
        assert load_checkpoint(path_without_reprs)["extra_tensors"] == {}

        fitted.load(path_without_reprs)
        assert fitted.train_reprs is None
        assert fitted.train_labels is None
        with self.assertRaises(RuntimeError):
            fitted.predict(TEST_SET)

    @pytest.mark.xdist_group(name="classification-ts2vec")
    def test_6_second_fit_does_not_checkpoint_old_representations(self):
        # A second fit() must reset the representations: checkpoints written during its training hold the encoder
        # of the new fit, so they must not carry the representations of the first one.
        saving_path = os.path.join(self.saving_path, "second_fit")
        model = TS2Vec(
            DATA["n_steps"],
            DATA["n_features"],
            n_classes=DATA["n_classes"],
            n_output_dims=self.d_vectorization,
            d_hidden=64,
            n_layers=2,
            epochs=EPOCHS,
            saving_path=saving_path,
            model_saving_strategy="all",
            device=DEVICE,
        )
        model.fit(TRAIN_SET)
        assert model.train_reprs is not None
        saved_before = self._checkpoint_files(saving_path)

        model.fit(TRAIN_SET)
        assert model.train_reprs is not None and model.train_labels is not None
        written_by_second_fit = self._checkpoint_files(saving_path) - saved_before
        # files written during training are saved before the representations are collected
        during_training = sorted(p for p in written_by_second_fit if "_epoch" in os.path.basename(p))
        assert during_training, "the second fit() saved no checkpoint during its training"
        for path in during_training:
            assert load_checkpoint(path)["extra_tensors"] == {}, f"{path} carries representations"

        restored = TS2Vec(
            DATA["n_steps"],
            DATA["n_features"],
            n_classes=DATA["n_classes"],
            n_output_dims=self.d_vectorization,
            d_hidden=64,
            n_layers=2,
            epochs=EPOCHS,
            device=DEVICE,
        )
        restored.load(during_training[0])
        with self.assertRaises(RuntimeError):
            restored.predict(TEST_SET)


if __name__ == "__main__":
    unittest.main()
