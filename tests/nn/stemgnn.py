"""StemGNN latent correlations over observed variables."""

# License: BSD-3-Clause

import torch

from pypots.imputation import StemGNN
from pypots.nn.modules.saits import ChannelwiseSaitsEmbedding


def test_stemgnn_graph_uses_final_temporal_state_of_each_variable():
    core = StemGNN(8, 3, 1, 2, 5, device="cpu", verbose=False).model.eval()
    assert isinstance(core.saits_embedding, ChannelwiseSaitsEmbedding)
    x = torch.randn(2, 8, 3)
    mask = torch.ones_like(x)
    mask[:, 2, 1] = 0
    x *= mask
    with torch.no_grad():
        core.saits_embedding.embedding_layer.weight[0, 1] = 0.5
    embedded = core.saits_embedding(x, mask)
    torch.testing.assert_close(embedded, x + 0.5 * mask)
    graph = core.backbone
    states = torch.stack([graph.GRU(series.unsqueeze(-1))[1][-1] for series in embedded.unbind(-1)], dim=1)
    scores = (states @ graph.weight_query) @ (states @ graph.weight_key).transpose(1, 2)
    expected = (scores / 5**0.5).softmax(-1).mean(0)
    _, attention = graph.latent_correlation_layer(embedded)
    torch.testing.assert_close(attention, (expected + expected.T) / 2)
    order = [2, 0, 1]
    _, permuted = graph.latent_correlation_layer(embedded[..., order])
    torch.testing.assert_close(permuted, attention[order][:, order])
    output = core({"X": x, "missing_mask": mask})
    reordered = core({"X": x[..., order], "missing_mask": mask[..., order]})
    torch.testing.assert_close(reordered["reconstruction"], output["reconstruction"][..., order])


def test_stemgnn_one_variable_has_no_edges_but_preserves_the_signal():
    core = StemGNN(8, 1, 1, 2, 5, device="cpu", verbose=False).model.eval()
    x = torch.randn(2, 8, 1, requires_grad=True)
    orders, attention = core.backbone.latent_correlation_layer(x)
    torch.testing.assert_close(attention, torch.zeros(1, 1))
    torch.testing.assert_close(orders[1], torch.eye(1))
    reconstruction = core({"X": x, "missing_mask": torch.ones_like(x)})["reconstruction"]
    reconstruction.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
