"""
The Mamba backbone modules of S-Mamba, including the selective state-space scan (S6) implemented
in pure PyTorch, the Mamba block, and the bidirectional Mamba encoder.

Refer to the papers
`Albert Gu and Tri Dao.
Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
arXiv preprint arXiv:2312.00752, 2023.
<https://arxiv.org/abs/2312.00752>`_ and

`Zihan Wang, Fanheng Kong, Shi Feng, Ming Wang, Xiaocui Yang, Han Zhao, Daling Wang, and Yifei Zhang.
Is Mamba Effective for Time Series Forecasting?
arXiv preprint arXiv:2403.11144, 2024.
<https://arxiv.org/abs/2403.11144>`_

Notes
-----
This implementation is inspired by the official ones
https://github.com/state-spaces/mamba and https://github.com/wzhwzhwzh0921/S-D-Mamba

"""

# Created by smellslikeml <smellslikeml@users.noreply.github.com>
# License: BSD-3-Clause

import math
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
) -> torch.Tensor:
    """The selective state-space scan (S6) of Mamba, implemented in pure PyTorch.

    The recurrence ``h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t`` is computed with the
    Hillis-Steele parallel prefix scan, which resolves the whole sequence in ``log2(seq_len)``
    vectorized steps instead of a sequential loop over the time steps. Because the discretized
    state-transition factors ``exp(delta_t * A)`` lie in (0, 1], the scan only multiplies exact
    bounded factors and adds bounded terms, so it is numerically stable without any approximation,
    at the cost of the extra memory that the parallel scan needs compared to the fused CUDA kernel
    of the official ``mamba-ssm`` implementation.

    Parameters
    ----------
    u :
        The input sequence of shape [batch_size, seq_len, d_inner].

    delta :
        The input-dependent discretization step sizes of shape [batch_size, seq_len, d_inner].

    A :
        The state transition matrix of shape [d_inner, d_state], whose entries are non-positive.

    B :
        The input-dependent matrix B of shape [batch_size, seq_len, d_state].

    C :
        The input-dependent matrix C of shape [batch_size, seq_len, d_state].

    D :
        The skip-connection (feedthrough) term of shape [d_inner].

    Returns
    -------
    y :
        The scan output of shape [batch_size, seq_len, d_inner].

    """
    delta_a = torch.exp(torch.einsum("bld,dn->bldn", delta, A))  # [batch_size, seq_len, d_inner, d_state]
    delta_b_u = torch.einsum("bld,bln->bldn", delta * u, B)  # [batch_size, seq_len, d_inner, d_state]

    # the Hillis-Steele parallel prefix scan of the linear recurrence
    #   h_t = delta_a_t * h_{t-1} + delta_b_u_t,
    # after the scan delta_b_u holds the hidden states h_t at every time step
    seq_len = delta_a.shape[1]
    offset = 1
    while offset < seq_len:
        delta_a_cur = delta_a[:, offset:]
        delta_b_u_cur = delta_b_u[:, offset:]
        delta_a_prev = delta_a[:, :-offset]
        delta_b_u_prev = delta_b_u[:, :-offset]
        # compose the recurrence pair of each position with the pair at `offset` steps earlier:
        #   h_t = a_t * h_{t-1} + b_t  and  h_{t-offset} = a_p * h_{t-offset-1} + b_p
        # give  h_t = (a_t * a_p) * h_{t-offset-1} + (a_t * b_p + b_t)
        delta_a = torch.cat([delta_a[:, :offset], delta_a_cur * delta_a_prev], dim=1)
        delta_b_u = torch.cat([delta_b_u[:, :offset], delta_a_cur * delta_b_u_prev + delta_b_u_cur], dim=1)
        offset *= 2

    y = torch.einsum("bldn,bln->bld", delta_b_u, C)
    y = y + u * D
    return y


class MambaBlock(nn.Module):
    """The Mamba block based on the selective state space model (S6), implemented in pure PyTorch
    following :cite:`gu2023mamba`. It is functionally equivalent to ``mamba_ssm.Mamba``, so that
    PyPOTS does not need the CUDA-dependent ``mamba-ssm`` package.

    Parameters
    ----------
    d_model :
        The dimension of the model's backbone.

    d_state :
        The dimension of the state space (the SSM state expansion factor).

    d_conv :
        The width of the local convolution.

    expand :
        The block expansion factor. The inner dimension is ``expand * d_model``.

    dt_rank :
        The rank of the low-rank projection of the discretization step size delta.
        If ``"auto"``, it is set as ``ceil(d_model / 16)``.

    dt_min :
        The lower bound for initializing the bias of the delta projection.

    dt_max :
        The upper bound for initializing the bias of the delta projection.

    bias :
        Whether to use a bias term in the input and output projections.

    conv_bias :
        Whether to use a bias term in the local convolution.

    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Union[str, int] = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        bias: bool = False,
        conv_bias: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = self.expand * self.d_model
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # initialize the state transition matrix with the S4D-real initialization
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # initialize dt_proj following the official Mamba implementation
        dt_init_std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.rand(self.d_inner) * (dt_max - dt_min) + dt_min
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # the inverse of the softplus function
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward processing of the Mamba block.

        Parameters
        ----------
        x :
            The input tensor of shape [batch_size, seq_len, d_model].

        Returns
        -------
        out :
            The output tensor of shape [batch_size, seq_len, d_model].

        """
        seq_len = x.shape[1]
        x_inner, gate = self.in_proj(x).chunk(2, dim=-1)
        # the causal local convolution: the left padding is removed to keep the sequence length
        x_inner = self.conv1d(x_inner.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x_inner = F.silu(x_inner)
        y = self._selective_state_space(x_inner)
        y = y * F.silu(gate)
        out = self.out_proj(y)
        return out

    def _selective_state_space(self, x: torch.Tensor) -> torch.Tensor:
        x_dbl = self.x_proj(x)
        delta, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        A = -torch.exp(self.A_log.float())
        y = selective_scan(x, delta, A, B, C, self.D)
        return y


class SMambaEncoderLayer(nn.Module):
    """The bidirectional Mamba encoder layer of S-Mamba :cite:`wang2024smamba`.
    Two Mamba blocks scan the sequence in the forward and the backward (time-flipped) directions,
    and their outputs are summed, followed by a feed-forward network, both with post normalization,
    following the official S-Mamba implementation.

    Parameters
    ----------
    d_model :
        The dimension of the model's backbone.

    d_ffn :
        The dimension of the hidden layer in the feed-forward network.

    d_state :
        The dimension of the state space (the SSM state expansion factor).

    d_conv :
        The width of the local convolution.

    expand :
        The block expansion factor.

    dt_rank :
        The rank of the low-rank projection of the discretization step size delta.

    dropout :
        The dropout rate in the feed-forward network.

    """

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Union[str, int] = "auto",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.mamba_fwd = MambaBlock(
            d_model,
            d_state,
            d_conv,
            expand,
            dt_rank,
        )
        self.mamba_bwd = MambaBlock(
            d_model,
            d_state,
            d_conv,
            expand,
            dt_rank,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ffn, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ffn, out_channels=d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward processing of the bidirectional Mamba encoder layer.

        Parameters
        ----------
        x :
            The input tensor of shape [batch_size, seq_len, d_model].

        Returns
        -------
        out :
            The output tensor of shape [batch_size, seq_len, d_model].

        """
        # the bidirectional Mamba branch: the backward direction processes the time-flipped sequence
        x = x + self.mamba_fwd(x) + self.mamba_bwd(x.flip(dims=[1])).flip(dims=[1])
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class BackboneSMamba(nn.Module):
    """The bidirectional Mamba encoder of S-Mamba :cite:`wang2024smamba`, which is a stack of
    bidirectional Mamba encoder layers followed by a final layer normalization.

    Parameters
    ----------
    n_layers :
        The number of stacked bidirectional Mamba encoder layers.

    d_model :
        The dimension of the model's backbone.

    d_ffn :
        The dimension of the hidden layer in the feed-forward network.

    d_state :
        The dimension of the state space (the SSM state expansion factor).

    d_conv :
        The width of the local convolution.

    expand :
        The block expansion factor.

    dt_rank :
        The rank of the low-rank projection of the discretization step size delta.

    dropout :
        The dropout rate in the feed-forward network.

    """

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_ffn: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Union[str, int] = "auto",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.enc_layer_stack = nn.ModuleList(
            [
                SMambaEncoderLayer(
                    d_model,
                    d_ffn,
                    d_state,
                    d_conv,
                    expand,
                    dt_rank,
                    dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward processing of the bidirectional Mamba encoder.

        Parameters
        ----------
        x :
            The input tensor of shape [batch_size, seq_len, d_model].

        Returns
        -------
        enc_output :
            The output tensor of shape [batch_size, seq_len, d_model].

        """
        enc_output = x
        for layer in self.enc_layer_stack:
            enc_output = layer(enc_output)
        enc_output = self.norm(enc_output)
        return enc_output
