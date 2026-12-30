"""Implementation of pypots.nn.modules.autoformer.autoencoder."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from torch import nn

from ..informer.autoencoder import InformerEncoder
from .layers import (
    AutoCorrelation,
    AutoformerEncoderLayer,
    SeasonalLayerNorm,
)


class DecompositionEncoder(InformerEncoder):
    """Encoder layers that each take a trend out of the series.

    A decoder expects only the seasonal part that is left. Without a decoder, ``with_trend`` adds the trends to it, as
    the decoder does (Eq. 4 of Autoformer); otherwise the level of a series would never reach the output.
    """

    def __init__(self, layers, norm_layer, with_trend):
        super().__init__(layers, norm_layer=norm_layer)
        self.with_trend = with_trend

    def forward(self, x, attn_mask=None):
        trend, attns = 0, []
        for layer in self.attn_layers:
            x, removed, attn = layer(x, attn_mask=attn_mask)
            trend = trend + removed
            attns.append(attn)
        x = self.norm(x)
        return (x + trend if self.with_trend else x), attns


class AutoformerEncoder(nn.Module):
    def __init__(
        self,
        n_layers,
        d_model,
        n_heads,
        d_ffn,
        factor,
        moving_avg_window_size,
        dropout,
        activation="relu",
        with_trend=True,
    ):
        super().__init__()

        self.encoder = DecompositionEncoder(
            [
                AutoformerEncoderLayer(
                    AutoCorrelation(factor, dropout),
                    d_model,
                    n_heads,
                    d_ffn,
                    moving_avg_window_size,
                    dropout,
                    activation,
                )
                for _ in range(n_layers)
            ],
            SeasonalLayerNorm(d_model),
            with_trend,
        )

    def forward(self, x, attn_mask=None):
        enc_out, attns = self.encoder(x, attn_mask)
        return enc_out, attns
