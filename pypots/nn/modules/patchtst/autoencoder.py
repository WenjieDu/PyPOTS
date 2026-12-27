"""Implementation of pypots.nn.modules.patchtst.autoencoder."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from torch import nn

from ....nn.modules.transformer import TransformerEncoder


class PatchtstEncoder(nn.Module):
    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ffn: int,
        dropout: float,
        attn_dropout: float,
    ):
        super().__init__()

        self.n_layers = n_layers
        self.d_model = d_model

        self.encoder = TransformerEncoder(
            n_layers,
            d_model,
            n_heads,
            d_k,
            d_v,
            d_ffn,
            dropout,
            attn_dropout,
        )

    def forward(self, x, attn_mask=None, *, n_features=None):

        enc_out, attns = self.encoder(x, attn_mask)

        n_features = self.d_model if n_features is None else n_features
        enc_out = enc_out.reshape(-1, n_features, enc_out.shape[-2], enc_out.shape[-1])
        # [bz, n_features, n_patches, d_model] -> [bz, n_features, d_model, n_patches]
        enc_out = enc_out.permute(0, 1, 3, 2)
        return enc_out, attns
