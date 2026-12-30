"""Implementation of pypots.nn.modules.crossformer.autoencoder."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from einops import rearrange
from torch import nn

from .layers import ScaleBlock


class CrossformerEncoder(nn.Module):
    def __init__(self, attn_layers):
        super().__init__()
        self.encode_blocks = nn.ModuleList(attn_layers)

    @classmethod
    def with_two_scales(cls, seg_num, win_size, d_model, n_heads, d_ff, depth, dropout, factor):
        """Build a fine scale and a second scale with merged segments."""
        return cls(
            [
                ScaleBlock(1, d_model, n_heads, d_ff, depth, dropout, seg_num, factor),
                ScaleBlock(
                    win_size, d_model, n_heads, d_ff, depth, dropout, (seg_num + win_size - 1) // win_size, factor
                ),
            ]
        )

    def forward(self, x, src_mask=None):
        attn_weights_collector = []
        enc_output = x

        for block in self.encode_blocks:
            enc_output, attn_weights = block(enc_output, src_mask)
            attn_weights_collector.append(attn_weights)

        return enc_output, attn_weights_collector


class CrossformerDecoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.decode_layers = nn.ModuleList(layers)

    def forward(self, x, cross):
        final_predict = None
        ts_d = x.shape[1]
        for i, layer in enumerate(self.decode_layers):
            cross_enc = cross[i]
            x, layer_predict = layer(x, cross_enc)
            if final_predict is None:
                final_predict = layer_predict
            else:
                final_predict = final_predict + layer_predict

        final_predict = rearrange(
            final_predict,
            "b (out_d seg_num) seg_len -> b (seg_num seg_len) out_d",
            out_d=ts_d,
        )

        return final_predict
