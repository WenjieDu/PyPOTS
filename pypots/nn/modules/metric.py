"""Implementation of pypots.nn.modules.metric."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import torch

from ..functional import (
    calc_acc,
    calc_pr_auc,
    calc_roc_auc,
)
from .loss import Criterion


def _positive_class_proba(logits: torch.Tensor, pos_label: int) -> np.ndarray:
    """Return the predicted probability of the positive class for each sample."""
    assert len(logits.shape) == 2 and logits.shape[1] > 1
    return torch.softmax(logits, dim=1)[:, pos_label].cpu().numpy()


class PR_AUC(Criterion):
    def __init__(self, pos_label: int = 1):
        super().__init__(lower_better=False)
        self.pos_label = pos_label

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        proba = _positive_class_proba(logits, self.pos_label)
        pr_auc, _, _, _ = calc_pr_auc(proba, targets.cpu().numpy(), self.pos_label)
        return torch.FloatTensor([pr_auc])


class ROC_AUC(Criterion):
    def __init__(self, pos_label: int = 1):
        super().__init__(lower_better=False)
        self.pos_label = pos_label

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        proba = _positive_class_proba(logits, self.pos_label)
        roc_auc, _, _, _ = calc_roc_auc(proba, targets.cpu().numpy(), self.pos_label)
        return torch.FloatTensor([roc_auc])


class Accuracy(Criterion):
    def __init__(self):
        super().__init__(lower_better=False)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        class_predictions = np.argmax(probabilities, axis=1)
        targets = targets.cpu().numpy()
        acc_score = calc_acc(class_predictions, targets)
        return torch.FloatTensor([acc_score])
