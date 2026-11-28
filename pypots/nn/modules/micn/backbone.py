"""Implementation of pypots.nn.modules.micn.backbone."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from torch import nn

from .layers import SeasonalPrediction


class BackboneMICN(nn.Module):
    def __init__(
        self,
        n_steps,
        n_features,
        n_pred_steps,
        n_pred_features,
        n_layers,
        d_model,
        decomp_kernel,
        isometric_kernel,
        conv_kernel: list,
    ):
        super().__init__()
        self.n_steps = n_steps
        self.n_features = n_features
        self.n_pred_steps = n_pred_steps
        self.n_pred_features = n_pred_features

        self.conv_trans = SeasonalPrediction(
            embedding_size=d_model,
            d_layers=n_layers,
            decomp_kernel=decomp_kernel,
            c_out=n_pred_features,
            conv_kernel=conv_kernel,
            isometric_kernel=isometric_kernel,
        )

    @classmethod
    def with_two_scales(cls, n_steps, d_model, n_pred_features, n_layers, short_kernel, long_kernel):
        """Build two convolution scales for the supplied embedding length."""
        conv_kernel = [short_kernel, long_kernel]
        decomp_kernel = [kernel + (1 - kernel % 2) for kernel in conv_kernel]
        isometric_kernel = [(n_steps + 2 * (kernel // 2)) // kernel for kernel in conv_kernel]
        return cls(
            n_steps, d_model, n_steps, n_pred_features, n_layers, d_model, decomp_kernel, isometric_kernel, conv_kernel
        )

    def forward(self, x):
        dec_out = self.conv_trans(x)
        return dec_out
