"""Tests for the validation metrics in pypots.nn.modules.metric."""

import numpy as np
import pytest
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from pypots.classification import SAITS
from pypots.nn.modules.metric import PR_AUC, ROC_AUC


@pytest.mark.parametrize("pos_label", [0, 1])
def test_roc_auc_uses_the_probability_of_the_positive_class(pos_label):
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1, 1, 0])
    scores = torch.softmax(logits, dim=1)[:, pos_label]
    expected = roc_auc_score(targets == pos_label, scores)

    value = ROC_AUC(pos_label=pos_label)(logits, targets)

    assert value.item() == pytest.approx(expected)


def _whole_set_score(metric, labels, scores):
    if metric is ROC_AUC:
        return roc_auc_score(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return auc(recall, precision)


@pytest.mark.parametrize("metric", [ROC_AUC, PR_AUC])
@pytest.mark.parametrize(
    "labels",
    [
        [0, 0, 0, 0, 0, 1, 0, 1],  # the first batch has one class only
        [1, 1, 1, 1, 0, 0, 0, 0],  # both batches have one class only
        [0, 1, 1, 0, 0, 1, 0, 1],  # both batches have both classes
    ],
)
def test_auc_of_a_validation_set_with_one_class_batches(metric, labels):
    y = np.array(labels)
    data = {"X": np.random.default_rng(0).normal(size=(8, 4, 2)).astype(np.float32), "y": y}
    torch.manual_seed(0)
    model = SAITS(4, 2, 2, 1, 4, 1, 4, 4, 8, epochs=1, batch_size=4, validation_metric=metric, device="cpu")

    model.fit(data, val_set=data)

    scores = model.predict_proba(data)[:, 1]
    batches = [slice(0, 4), slice(4, 8)]
    if all(len(set(y[batch])) == 2 for batch in batches):
        expected = np.mean([_whole_set_score(metric, y[batch], scores[batch]) for batch in batches])
    else:
        expected = _whole_set_score(metric, y, scores)
    assert model.best_loss == pytest.approx(expected)
