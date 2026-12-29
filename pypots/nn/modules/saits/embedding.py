"""Implementation of pypots.nn.modules.saits.embedding."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn

from ..transformer import PositionalEncoding


class SaitsEmbedding(nn.Module):
    """The embedding method from the SAITS paper :cite:`du2023SAITS`.

    When supplied, the observation mask is concatenated with values along the last axis before a dense linear projection.
    For [batch, steps, features] input this mixes feature channels jointly; transposing the time and
    feature axes before embedding instead projects each channel independently across time.

    Parameters
    ----------
    d_in :
        The input dimension.

    d_out :
        The output dimension.

    with_pos :
        Whether to add positional encoding.

    n_max_steps :
        The maximum number of steps.
        It only works when ``with_pos`` is True.

    dropout :
        The dropout rate.

    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        with_pos: bool,
        n_max_steps: int = 1000,
        dropout: float = 0,
    ):
        super().__init__()
        self.with_pos = with_pos
        self.dropout_rate = dropout

        self.embedding_layer = nn.Linear(d_in, d_out)
        self.position_enc = PositionalEncoding(d_out, n_positions=n_max_steps) if with_pos else None
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else None

    def forward(self, X, missing_mask=None):
        if missing_mask is not None:
            X = torch.cat([X, missing_mask], dim=2)

        X_embedding = self.embedding_layer(X)

        if self.with_pos:
            X_embedding = self.position_enc(X_embedding)
        if self.dropout_rate > 0:
            X_embedding = self.dropout(X_embedding)

        return X_embedding


class ChannelwiseSaitsEmbedding(nn.Module):
    """Embed values and their observation mask without mixing channels.

    This adapts the value-and-mask input of :class:`SaitsEmbedding` to one
    affine map per channel and preserves the input width. A zero-filled
    missing point maps to the shared bias or its channel's bias in individual
    mode. The affine map adds missingness information while preserving the
    channel independence of the original model.

    Parameters
    ----------
    n_features :
        The number of input and output channels.

    individual :
        Whether to learn a separate affine map per channel. The default shares
        one affine map across all channels.
    """

    def __init__(self, n_features: int, individual: bool = False):
        super().__init__()
        self.individual = individual
        if individual:
            self.weight = nn.Parameter(torch.tensor([1.0, 0.0]).repeat(n_features, 1))
            self.bias = nn.Parameter(torch.zeros(n_features))
        else:
            self.embedding_layer = nn.Linear(2, 1)
            with torch.no_grad():
                self.embedding_layer.weight[0, 0] = 1
                self.embedding_layer.weight[0, 1] = 0
                nn.init.zeros_(self.embedding_layer.bias)

    def forward(self, X: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        """Map zero-filled values and a 1-for-observed mask of shape [B, T, N] to [B, T, N]."""
        if self.individual:
            return X * self.weight[:, 0] + missing_mask * self.weight[:, 1] + self.bias
        return self.embedding_layer(torch.stack((X, missing_mask), dim=-1)).squeeze(-1)
