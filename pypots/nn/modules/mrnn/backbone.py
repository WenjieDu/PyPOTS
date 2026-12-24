"""Implementation of pypots.nn.modules.mrnn.backbone."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn

from ..rnn_fallback import gru as device_adaptive_gru
from .layers import MrnnFcnRegression


class BackboneMRNN(nn.Module):
    def __init__(self, n_steps, n_features, rnn_hidden_size):
        super().__init__()

        self.n_steps = n_steps
        self.n_features = n_features
        self.rnn_hidden_size = rnn_hidden_size

        # The interpolation block learns the parameters of each feature separately (Section 4.2 of the paper).
        # fused nn.GRU on CUDA/CPU; unfused GRUCell step-loops on Ascend NPU (fp32-safe there)
        self.f_rnn = nn.ModuleList(device_adaptive_gru(3, rnn_hidden_size, batch_first=True) for _ in range(n_features))
        self.b_rnn = nn.ModuleList(device_adaptive_gru(3, rnn_hidden_size, batch_first=True) for _ in range(n_features))
        self.concated_hidden_project = nn.ModuleList(nn.Linear(rnn_hidden_size * 2, 1) for _ in range(n_features))
        self.fcn_regression = MrnnFcnRegression(n_features)

    @staticmethod
    def _hidden_states(rnn, inputs, feature_idx):
        z = torch.stack([inputs[key][:, :, feature_idx] for key in ("X", "missing_mask", "deltas")], dim=2)
        # Each state gets the inputs before its own step, so that a value is not used to estimate itself.
        lagged = torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], dim=1)
        return rnn(lagged)[0]

    def interpolate(self, inputs, feature_idx):
        hidden_states_f = self._hidden_states(self.f_rnn[feature_idx], inputs["forward"], feature_idx)
        hidden_states_b = self._hidden_states(self.b_rnn[feature_idx], inputs["backward"], feature_idx)
        hidden_states = torch.cat([hidden_states_f, torch.flip(hidden_states_b, dims=[1])], dim=2)
        return self.concated_hidden_project[feature_idx](hidden_states)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X = inputs["forward"]["X"]
        M = inputs["forward"]["missing_mask"]

        RNN_estimation = torch.concat([self.interpolate(inputs, f) for f in range(self.n_features)], dim=2)
        RNN_imputed_data = M * X + (1 - M) * RNN_estimation
        FCN_estimation = self.fcn_regression(X, M, RNN_estimation)
        return RNN_estimation, RNN_imputed_data, FCN_estimation
