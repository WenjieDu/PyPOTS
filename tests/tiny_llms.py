"""
Tiny offline stand-ins for the pretrained language models that LLM-based time-series models load.

The patched ``from_pretrained`` calls return randomly initialized models with tiny configs, so tests exercise the code
paths, shapes and the fit/predict/save/load flow on CPU in seconds, without downloads. They do not check pretrained
weights or accuracy.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer, T5Config, T5EncoderModel

TINY_T5_WIDTH = 8
TINY_LLM_WIDTH = 16
GPT4TS_WIDTH = 768  # GPT4TS hard-codes GPT-2's hidden size
_VOCAB_SIZE = 64


class _WordTokenizer:
    """Tokenizer stub with the interface TimeLLM uses: special tokens and batch encoding to ``input_ids``."""

    eos_token = "<eos>"
    pad_token = None

    def add_special_tokens(self, tokens: dict) -> None:
        self.pad_token = tokens.get("pad_token", self.pad_token)

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=2048):
        texts = [texts] if isinstance(texts, str) else texts
        # deterministic ids in [1, vocab); 0 pads
        ids = [[1 + sum(word.encode()) % (_VOCAB_SIZE - 1) for word in text.split()][:max_length] for text in texts]
        width = max(map(len, ids))
        return SimpleNamespace(input_ids=torch.tensor([row + [0] * (width - len(row)) for row in ids]))


@contextmanager
def tiny_t5():
    """Replace ``T5EncoderModel.from_pretrained``, e.g. ``t5-small`` for the legacy MOMENT path."""
    config = T5Config(
        vocab_size=_VOCAB_SIZE,
        d_model=TINY_T5_WIDTH,
        d_ff=16,
        d_kv=4,
        num_layers=1,
        num_heads=2,
        dropout_rate=0.0,
    )
    with patch.object(T5EncoderModel, "from_pretrained", side_effect=lambda *args, **kwargs: T5EncoderModel(config)):
        yield


@contextmanager
def tiny_gpt2(width: int, tokenizer: bool = False):
    """Replace ``GPT2Model.from_pretrained`` and, optionally, ``GPT2Tokenizer.from_pretrained``."""
    config = GPT2Config(
        vocab_size=_VOCAB_SIZE,
        n_positions=1024,
        n_embd=width,
        n_layer=1,
        n_head=2,
        n_inner=32,
    )
    with patch.object(GPT2Model, "from_pretrained", side_effect=lambda *args, **kwargs: GPT2Model(config)):
        if not tokenizer:
            yield
            return
        with patch.object(GPT2Tokenizer, "from_pretrained", side_effect=lambda *args, **kwargs: _WordTokenizer()):
            yield
