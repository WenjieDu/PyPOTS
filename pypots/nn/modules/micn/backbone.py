"""Implementation of pypots.nn.modules.micn.backbone."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from torch import nn

from .layers import SeasonalPrediction


class BackboneMICN(nn.Module):
    """
    The seasonal prediction block of MICN: MIC layers and a projection to the output channels.

    ``n_steps`` is the length of the embedding that the layers receive. A forecaster appends placeholders for its
    horizon, so there it is the input window plus the horizon.
    """

    def __init__(self, n_steps, n_pred_features, n_layers, d_model, conv_kernel: list, dropout=0.05):
        super().__init__()
        self.n_steps = n_steps
        self.n_pred_features = n_pred_features

        self.conv_trans = SeasonalPrediction(
            embedding_size=d_model,
            d_layers=n_layers,
            decomp_kernel=self.decomposition_kernels(conv_kernel),
            c_out=n_pred_features,
            conv_kernel=conv_kernel,
            # as long as the downsampled sequence, so that the isometric convolution keeps its length
            isometric_kernel=[(n_steps + 2 * (kernel // 2)) // kernel for kernel in conv_kernel],
            dropout=dropout,
        )

    @staticmethod
    def decomposition_kernels(conv_kernel):
        """The moving average windows of the convolution scales: the next odd number for an even kernel."""
        return [kernel + (1 - kernel % 2) for kernel in conv_kernel]

    @classmethod
    def with_two_scales(cls, n_steps, d_model, n_pred_features, n_layers, short_kernel, long_kernel):
        """Build two convolution scales for the supplied embedding length."""
        return cls(n_steps, n_pred_features, n_layers, d_model, [short_kernel, long_kernel])

    def forward(self, x):
        dec_out = self.conv_trans(x)
        return dec_out
