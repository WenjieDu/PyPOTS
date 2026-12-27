"""
The autoencoder of S-Mamba for the time-series imputation task, assembling the embedding layer,
the bidirectional Mamba encoder, and the reconstruction head.
"""

# Created by smellslikeml <smellslikeml@users.noreply.github.com>
# License: BSD-3-Clause

from typing import Union

import torch
import torch.nn as nn

from ..saits import SaitsEmbedding
from .backbone import BackboneSMamba


class SMambaAutoEncoder(nn.Module):
    """The S-Mamba autoencoder for imputation, which embeds the input time series together with its
    missingness mask (as an extra input channel, following the SAITS convention), encodes it with the
    bidirectional Mamba encoder, and reconstructs the time series with a linear head.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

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
        The dropout rate.

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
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
        self.n_steps = n_steps
        self.n_features = n_features

        # embed the input with its missingness mask concatenated as an extra input channel;
        # no positional encoding is applied because the Mamba scan is order-aware by design
        self.embedding = SaitsEmbedding(n_features * 2, d_model, with_pos=False)
        self.backbone = BackboneSMamba(
            n_layers=n_layers,
            d_model=d_model,
            d_ffn=d_ffn,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=dt_rank,
            dropout=dropout,
        )
        self.output_projection = nn.Linear(d_model, n_features)

    def forward(self, X: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        """Forward processing of the S-Mamba autoencoder.

        Parameters
        ----------
        X :
            The input time series of shape [batch_size, n_steps, n_features],
            whose missing values are filled with zeros.

        missing_mask :
            The missingness mask of X, of the same shape as X, with 1 indicating observed values
            and 0 indicating missing values.

        Returns
        -------
        reconstruction :
            The reconstructed time series of shape [batch_size, n_steps, n_features].

        """
        enc_output = self.embedding(X, missing_mask)
        enc_output = self.backbone(enc_output)
        reconstruction = self.output_projection(enc_output)
        return reconstruction
