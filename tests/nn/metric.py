"""Tests for the validation metrics in pypots.nn.modules.metric."""

import pytest
import torch
from sklearn.metrics import roc_auc_score

from pypots.nn.modules.metric import ROC_AUC


@pytest.mark.parametrize("pos_label", [0, 1])
def test_roc_auc_uses_the_probability_of_the_positive_class(pos_label):
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1, 1, 0])
    scores = torch.softmax(logits, dim=1)[:, pos_label]
    expected = roc_auc_score(targets == pos_label, scores)

    value = ROC_AUC(pos_label=pos_label)(logits, targets)

    assert value.item() == pytest.approx(expected)
