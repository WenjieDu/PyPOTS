"""
The backbone of SeFT (Set Functions for Time Series).

Refer to the paper
`Max Horn, Michael Moor, Christian Bock, Bastian Rieck, and Karsten Borgwardt.
Set Functions for Time Series.
In the 37th International Conference on Machine Learning, 2020.
<https://proceedings.mlr.press/v119/horn20a.html>`_

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn


def _dense(d_in: int, d_out: int) -> nn.Sequential:
    """A ReLU layer with the He initialization of the official code."""
    linear = nn.Linear(d_in, d_out)
    nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
    nn.init.zeros_(linear.bias)
    return nn.Sequential(linear, nn.ReLU())


def _mlp(d_in: int, d_hidden: int, n_layers: int, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    for i in range(n_layers):
        layers += [_dense(d_in if i == 0 else d_hidden, d_hidden), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class SeftAttentionPooling(nn.Module):
    """The attention-based aggregation of SeFT, Section 3.3 of the paper.

    A small set function summarizes all elements. The summary and an element together give the element's key, and one
    learned query for each head turns the keys into weights. The queries start at zero, so that every head starts as the
    mean. Elements do not attend to each other, which keeps the cost linear in their number.

    Parameters
    ----------
    d_input :
        The size of the set elements.

    n_heads :
        The number of heads. Each gives its own weighted sum.

    dropout :
        The probability of leaving an element out of a head during training.

    d_hidden, d_summary, d_key :
        The hidden size of the small set function, the size of the summary and the size of keys and queries. The
        defaults are the only values in the official hyperparameter search.
    """

    def __init__(
        self,
        d_input: int,
        n_heads: int,
        dropout: float = 0.0,
        d_hidden: int = 64,
        d_summary: int = 128,
        d_key: int = 128,
    ):
        super().__init__()
        self.d_key = d_key
        self.dropout = dropout
        self.element_encoder = nn.Sequential(_mlp(d_input, d_hidden, 2), _dense(d_hidden, d_summary))
        self.summary_encoder = _dense(d_summary, d_summary)
        self.keys = nn.Linear(d_input + d_summary, n_heads * d_key, bias=False)
        nn.init.kaiming_uniform_(self.keys.weight, nonlinearity="relu")
        self.queries = nn.Parameter(torch.zeros(n_heads, d_key))

    def forward(self, x: torch.Tensor, values: torch.Tensor = None, observed: torch.Tensor = None) -> torch.Tensor:
        """Pool ``values``, or ``x`` itself, with weights computed from ``x``.

        Parameters
        ----------
        x :
            The set elements, of shape (batch_size, set_size, d_input).

        values :
            What to sum, of shape (batch_size, set_size, d_values).

        observed :
            A boolean mask of shape (batch_size, set_size), False for places that hold no element. All are elements if
            it is not given. An empty set gives zeros.

        Returns
        -------
        torch.Tensor
            The weighted sums, of shape (batch_size, n_heads, d_values).
        """
        values = x if values is None else values
        observed = torch.ones_like(x[..., 0], dtype=torch.bool) if observed is None else observed
        size = observed.sum(1, keepdim=True).clamp(min=1)
        summary = (self.element_encoder(x) * observed.unsqueeze(-1)).sum(1) / size
        summary = self.summary_encoder(summary).unsqueeze(1).expand(-1, x.shape[1], -1)
        keys = self.keys(torch.cat([x, summary], dim=-1)).unflatten(-1, self.queries.shape)
        scores = (keys * self.queries).sum(-1) / self.d_key**0.5  # (batch_size, set_size, n_heads)
        if self.training and self.dropout > 0:
            scores = scores.masked_fill(torch.rand_like(scores) < self.dropout, -1e9)
        absent = ~observed & observed.any(1, keepdim=True)  # an empty set would give a softmax of nothing
        weights = scores.masked_fill(absent.unsqueeze(-1), -torch.inf).softmax(1) * observed.unsqueeze(-1)
        return weights.transpose(1, 2) @ values


class BackboneSeFT(nn.Module):
    """Backbone of SeFT (Set Functions for Time Series).

    Every observed value becomes a set element of its encoded time, the value and its feature as a one-hot vector. A
    network ``h`` encodes each element alone, the attention pools them, and a network ``g`` turns the concatenated heads
    into class logits.

    The official code adds the static variables of a patient as one more element. PyPOTS has no such input.

    Parameters
    ----------
    n_steps :
        Number of time steps in the input time series.
    n_features :
        Number of features (channels) in the time series.
    n_classes :
        Number of output classes.
    n_layers :
        Number of hidden layers in ``h`` and in ``g``.
    n_heads :
        Number of attention heads.
    d_model :
        Size of an encoded element, and of the sum of each head.
    d_ffn :
        Size of the hidden layers in ``h`` and in ``g``.
    dropout :
        Dropout probability in ``h`` and in ``g``.
    attn_dropout :
        Probability of leaving an element out of a head during training.
    d_time :
        Size of the time encoding, an even number.
    max_timescale :
        The longest scale of the time encoding, in time steps.
    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_classes: int,
        n_layers: int,
        n_heads: int,
        d_model: int,
        d_ffn: int,
        dropout: float = 0.0,
        attn_dropout: float = 0.1,
        d_time: int = 4,
        max_timescale: float = 100.0,
    ):
        super().__init__()
        assert d_time > 0 and d_time % 2 == 0, f"d_time must be a positive even number, but got {d_time}"
        self.n_steps = n_steps
        self.n_features = n_features

        time = torch.arange(n_steps).unsqueeze(1) / max_timescale ** torch.linspace(0, 1, d_time // 2)
        self.register_buffer("time_encoding", torch.cat([time.sin(), time.cos()], dim=1), persistent=False)

        d_element = d_time + 1 + n_features
        self.h = nn.Sequential(_mlp(d_element, d_ffn, n_layers, dropout), _dense(d_ffn, d_model))
        self.attention = SeftAttentionPooling(d_element, n_heads, attn_dropout)
        self.g = nn.Sequential(_mlp(n_heads * d_model, d_ffn, n_layers, dropout), nn.Linear(d_ffn, n_classes))

    def forward(self, X: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        X :
            Time-series data of shape (batch_size, n_steps, n_features), with zeros in place of missing values.
        missing_mask :
            Binary mask of the same shape. ``1`` indicates an observed value, ``0`` a missing one.

        Returns
        -------
        torch.Tensor
            Class logits of shape (batch_size, n_classes).
        """
        shape = X.shape
        time = self.time_encoding.view(1, self.n_steps, 1, -1).expand(shape[0], -1, shape[2], -1)
        feature = torch.eye(shape[2], dtype=X.dtype, device=X.device).expand(*shape, -1)
        elements = torch.cat([time, X.unsqueeze(-1), feature], dim=-1).flatten(1, 2)
        pooled = self.attention(elements, self.h(elements), missing_mask.flatten(1).bool())
        return self.g(pooled.flatten(1))
