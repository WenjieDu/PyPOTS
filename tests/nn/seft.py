"""SeFT must read a sample as the set of its observed values."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from pypots.nn.modules.seft import BackboneSeFT


def test_a_sample_is_the_set_of_its_observed_values():
    torch.manual_seed(0)
    model = BackboneSeFT(n_steps=5, n_features=3, n_classes=2, n_layers=2, n_heads=4, d_model=8, d_ffn=16).eval()
    torch.nn.init.normal_(model.attention.queries)  # they start at zero, where every weight is equal
    X, mask = torch.randn(4, 5, 3), (torch.rand(4, 5, 3) < 0.6).float()
    logits = model(X * mask, mask)
    assert torch.equal(logits, model(X * mask + 9 * (1 - mask), mask))  # nothing is read at a missing place

    # Without padding, in reverse order, and with the weights of the paper's equation: the same logits.
    for sample in range(len(X)):
        step, feature = mask[sample].nonzero().flip(0).T
        one_hot = torch.eye(3)[feature]
        elements = torch.cat([model.time_encoding[step], X[sample, step, feature][:, None], one_hot], 1)[None]
        pooled = model.attention(elements, model.h(elements))
        torch.testing.assert_close(model.g(pooled.flatten(1))[0], logits[sample])

    # A sample without any observed value still gets an answer and gradients.
    model.train()
    model(X * 0, mask * 0).sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
