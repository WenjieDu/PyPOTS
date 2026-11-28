"""Torch modules for time/feature projections, an MLP, and block adaptation."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn


class TimeLinear(nn.Linear):
    """Project the time axis of a batch-first [B, L, D] tensor."""

    def __init__(self, in_len: int, out_len: int):
        super().__init__(in_len, out_len)

    def forward(self, x):
        return super().forward(x.transpose(-1, -2)).transpose(-1, -2)


class FeatureLinear(nn.Linear):
    """Project the feature axis of a batch-first [B, L, D] tensor."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__(d_in, d_out)


class MLP(nn.Sequential):
    """Apply the same one-hidden-layer MLP at each time step."""

    def __init__(self, d_in: int, d_out: int, d_hidden: int, activation: str, dropout: float):
        activation_cls = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        super().__init__(nn.Linear(d_in, d_hidden), activation_cls(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))


class SwapAxes(nn.Module):
    """Exchange the time and feature axes of a rank-three tensor."""

    def forward(self, x):
        return x.transpose(1, 2)


class Add(nn.Module):
    """Add two tensors of the same shape."""

    def forward(self, x, y):
        return x + y


class Multiply(nn.Module):
    """Multiply two tensors of the same shape element-wise."""

    def forward(self, x, y):
        return x * y


class Concat(nn.Module):
    """Concatenate two rank-three tensors along one axis."""

    def __init__(self, axis: int):
        super().__init__()
        self.axis = axis

    def forward(self, x, y):
        return torch.cat([x, y], dim=self.axis)


class RevINNorm(nn.Module):
    """Normalize each channel with PyPOTS RevIN and expose its statistics as an explicit tensor.

    Returns the normalized series and ``stats`` of shape ``[B, 4, C]``, stacking the mean, standard deviation, affine
    weight and affine bias, so that ``RevINDenorm`` can invert the transform without hidden module state. Gradients
    reach the affine parameters through ``stats``.
    """

    def __init__(self, n_features: int, affine: bool):
        super().__init__()
        from ..modules.revin import RevIN

        self.revin = RevIN(n_features, affine=affine)

    def forward(self, x, missing_mask):
        normalized = self.revin(x, missing_mask, mode="norm")
        batch, channels = x.shape[0], x.shape[-1]
        if self.revin.affine:
            weight, bias = self.revin.affine_weight, self.revin.affine_bias
        else:
            weight, bias = x.new_ones(channels), x.new_zeros(channels)
        stats = torch.cat(
            [
                self.revin.mean.reshape(batch, 1, channels),
                self.revin.stdev.reshape(batch, 1, channels),
                weight.expand(batch, 1, channels),
                bias.expand(batch, 1, channels),
            ],
            dim=1,
        )
        return normalized, stats


class RevINDenorm(nn.Module):
    """Invert RevINNorm for the first D channels, using the statistics tensor it produced."""

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, y, stats):
        stats = stats[..., : y.shape[-1]]
        mean, stdev, weight, bias = stats[:, 0:1], stats[:, 1:2], stats[:, 2:3], stats[:, 3:4]
        return ((y - bias) / (weight + self.eps)) * stdev + mean


class _BlockAdapter(nn.Module):
    """Expose the declared positional inputs and a single tensor output."""

    def __init__(self, module, input_names, call_kwargs, select):
        super().__init__()
        self.module = module
        self._input_names = tuple(input_names)
        self._call_kwargs = dict(call_kwargs)
        self._select = select

    def forward(self, *inputs):
        if len(inputs) != len(self._input_names):
            raise TypeError(f"Expected {len(self._input_names)} positional inputs ({', '.join(self._input_names)})")
        output = self.module(*inputs, **self._call_kwargs)
        if self._select is None:
            return output
        if isinstance(self._select, tuple):
            return tuple(output[index] for index in self._select)
        return output[self._select]
