"""Implementation of pypots.nn.modules.vader.layers."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter


class ImplicitImputation(nn.Module):
    """Fill the gaps with one learned value for each time step and feature, and keep the observed values (Eq. 5)."""

    def __init__(self, n_steps: int, d_input: int):
        super().__init__()
        self.expected_values = Parameter(torch.zeros(n_steps, d_input))

    def forward(self, X: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        return X * missing_mask + self.expected_values * (1 - missing_mask)


class PeepholeLSTMCell(nn.LSTMCell):
    """
    An LSTM cell whose gates also see their own cell state, each through one weight (Gers et al., 2002). The input and
    the forget gate see the previous cell state, and the output gate sees the new one.
    """

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super().__init__(input_size, hidden_size, bias)
        self.peepholes = Parameter(torch.empty(3, hidden_size))  # of the input, the forget and the output gate
        self.reset_parameters()

    def forward(
        self,
        X: torch.Tensor,
        hx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hx is None:
            zeros = torch.zeros(X.size(0), self.hidden_size, dtype=X.dtype, device=X.device)
            hx = (zeros, zeros)

        h, c = hx
        weighted = F.linear(X, self.weight_ih, self.bias_ih) + F.linear(h, self.weight_hh, self.bias_hh)
        i, f, g, o = weighted.chunk(4, dim=1)
        peephole_i, peephole_f, peephole_o = self.peepholes

        c = torch.sigmoid(f + peephole_f * c) * c + torch.sigmoid(i + peephole_i * c) * torch.tanh(g)
        h = torch.sigmoid(o + peephole_o * c) * torch.tanh(c)
        return h, c


class GMMLayer(nn.Module):
    def __init__(self, d_hidden: int, n_clusters: int):
        super().__init__()
        self.mu_c_unscaled = Parameter(torch.Tensor(n_clusters, d_hidden))
        self.var_c_unscaled = Parameter(torch.Tensor(n_clusters, d_hidden))
        self.phi_c_unscaled = Parameter(torch.Tensor(n_clusters))

    def set_values(
        self,
        mu: torch.Tensor,
        var: torch.Tensor,
        phi: torch.Tensor,
    ) -> None:
        assert mu.shape == self.mu_c_unscaled.shape
        assert var.shape == self.var_c_unscaled.shape
        assert phi.shape == self.phi_c_unscaled.shape
        with torch.no_grad():  # in place, so that the optimizer goes on training them
            self.mu_c_unscaled.copy_(mu)
            self.var_c_unscaled.copy_(var)
            self.phi_c_unscaled.copy_(phi)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_c = self.mu_c_unscaled
        var_c = F.softplus(self.var_c_unscaled)
        phi_c = torch.softmax(self.phi_c_unscaled, dim=0)
        return mu_c, var_c, phi_c
