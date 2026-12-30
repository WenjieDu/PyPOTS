"""Implementation of pypots.nn.modules.stemgnn.backbone."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn

from ..rnn_fallback import gru as device_adaptive_gru
from .layers import StockBlockLayer


class BackboneStemGNN(nn.Module):
    def __init__(
        self,
        units,
        stack_cnt,
        time_step,
        multi_layer,
        horizon=1,
        dropout_rate=0.5,
        leaky_rate=0.2,
    ):
        super().__init__()

        self.unit = units
        self.stack_cnt = stack_cnt
        self.time_step = time_step
        self.horizon = horizon
        self.weight_key = nn.Parameter(torch.empty(units, units))
        self.weight_query = nn.Parameter(torch.empty(units, units))
        nn.init.xavier_uniform_(self.weight_key)
        nn.init.xavier_uniform_(self.weight_query)
        self.GRU = device_adaptive_gru(1, units, batch_first=True)
        self.multi_layer = multi_layer
        self.stock_block = nn.ModuleList()
        self.stock_block.extend(
            [StockBlockLayer(self.time_step, self.unit, self.multi_layer, stack_cnt=i) for i in range(self.stack_cnt)]
        )
        self.fc = nn.Sequential(
            nn.Linear(int(self.time_step), int(self.time_step)),
            nn.LeakyReLU(),
            nn.Linear(int(self.time_step), self.horizon),
        )
        self.dropout = nn.Dropout(p=dropout_rate)

    @staticmethod
    def get_laplacian(graph, normalize):
        """
        return the laplacian of the graph.
        :param graph: the adjacency matrix, [N, N].
        :param normalize: whether to used the normalized laplacian.
        :return: graph laplacian.
        """
        if normalize:
            # An isolated node has no normalized neighbors, so its Laplacian row is the identity.
            degree = graph.sum(dim=-1)
            D = torch.diag(degree.masked_fill(degree == 0, 1).rsqrt())
            L = torch.eye(graph.size(0), device=graph.device, dtype=graph.dtype) - torch.mm(torch.mm(D, graph), D)
        else:
            D = torch.diag(torch.sum(graph, dim=-1))
            L = D - graph
        return L

    @staticmethod
    def cheb_polynomial(laplacian):
        """
        Compute the Chebyshev Polynomial, according to the graph laplacian.
        :param laplacian: the graph laplacian, [N, N].
        :return: the multi order Chebyshev laplacian, [K, N, N].
        """
        N = laplacian.size(0)  # [N, N]
        laplacian = laplacian.unsqueeze(0)
        first_laplacian = torch.zeros([1, N, N], device=laplacian.device, dtype=torch.float)
        second_laplacian = laplacian
        third_laplacian = (2 * torch.matmul(laplacian, second_laplacian)) - first_laplacian
        forth_laplacian = 2 * torch.matmul(laplacian, third_laplacian) - second_laplacian
        multi_order_laplacian = torch.cat([first_laplacian, second_laplacian, third_laplacian, forth_laplacian], dim=0)
        return multi_order_laplacian

    def latent_correlation_layer(self, x):
        batch, steps, nodes = x.shape
        _, hidden = self.GRU(x.transpose(1, 2).reshape(batch * nodes, steps, 1))
        states = hidden[-1].reshape(batch, nodes, self.unit)
        attention = self.self_graph_attention(states).mean(dim=0)
        attention = 0.5 * (attention + attention.T)
        laplacian = self.get_laplacian(attention, normalize=True)
        return self.cheb_polynomial(laplacian), attention

    def self_graph_attention(self, input):
        """Project the final state of each variable as in StemGNN Eq. 3."""
        query = input @ self.weight_query
        key = input @ self.weight_key
        scores = (query @ key.transpose(1, 2)) / self.unit**0.5
        if scores.size(1) == 1:
            return scores * 0
        return self.dropout(scores.softmax(dim=-1))

    @staticmethod
    def graph_fft(input, eigenvectors):
        return torch.matmul(eigenvectors, input)

    def forward(self, x):
        mul_L, attention = self.latent_correlation_layer(x)
        X = x.unsqueeze(1).permute(0, 1, 3, 2).contiguous()

        result = None
        for stack_i in range(self.stack_cnt):
            forecast, X = self.stock_block[stack_i](X, mul_L)
            if stack_i == 0:
                result = forecast
            else:
                result += forecast  # residual connection

        forecast_result = self.fc(result)
        if forecast_result.size()[-1] == 1:
            return forecast_result.unsqueeze(1).squeeze(-1), attention
        else:
            return forecast_result.permute(0, 2, 1).contiguous(), attention
