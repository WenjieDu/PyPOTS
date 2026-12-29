"""Implementation of pypots.nn.modules.mrnn.layers."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
import torch.nn.functional as F
from torch import nn


class MrnnFcnRegression(nn.Module):
    """The imputation block of M-RNN, Section 4.3 of the paper: it estimates each feature from the interpolated values
    and masks of all features and the observed values of the other features.

    ``U`` has a zero diagonal and ``W`` acts on each feature alone, so an estimate never sees its own observed value.
    The output is linear. The paper names no activation function, and the official code uses a sigmoid for data in [0, 1].
    """

    def __init__(self, feature_num):
        super().__init__()
        self.U = nn.Parameter(nn.init.xavier_uniform_(torch.empty(feature_num, feature_num)))
        self.V1 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(feature_num, feature_num)))
        self.V2 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(feature_num, feature_num)))
        self.beta = nn.Parameter(torch.randn(feature_num))
        self.W = nn.Parameter(torch.randn(feature_num))
        self.alpha = nn.Parameter(torch.randn(feature_num))
        self.register_buffer("m", 1 - torch.eye(feature_num))

    def forward(self, x, missing_mask, interpolation):
        h_t = torch.sigmoid(
            F.linear(x, self.U * self.m)
            + F.linear(interpolation, self.V1)
            + F.linear(missing_mask, self.V2)
            + self.beta
        )
        return self.W * h_t + self.alpha
