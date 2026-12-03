"""Read tensor-only PyPOTS checkpoints for composition."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from pickle import UnpicklingError

import torch

from ..base import _TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY


def read_weights(path):
    """Return a plain-metadata checkpoint and its state dictionary."""
    if not _TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY:
        raise RuntimeError("Loading composed checkpoints requires a PyTorch with weights_only support")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, EOFError) as error:
        raise ValueError(f"Cannot read {path!s} as a weights-only PyPOTS checkpoint") from error
    state = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
    if state is None:
        raise ValueError("checkpoint does not contain a model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("checkpoint model_state_dict must be a dictionary")
    return checkpoint, state


def initialize_ts2vec(encoder, path, n_layers):
    """Initialize a TS2Vec encoder using a representation or classification checkpoint."""
    try:
        checkpoint, state = read_weights(path)
        metadata = checkpoint.get("hyperparameters")
        if checkpoint.get("model_class") != "TS2Vec" or not isinstance(metadata, dict):
            raise ValueError("Save a TS2Vec representation or classification model as the pretrained source.")
        expected = {
            "n_features": encoder.n_features,
            "n_output_dims": encoder.n_pred_features,
            "d_hidden": encoder.d_hidden,
            "n_layers": n_layers,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"TS2Vec checkpoint {key} is {metadata.get(key)!r}; the stage expects {value}.")
        encoder.load_state_dict(
            {
                key.removeprefix("encoder."): tensor
                for key, tensor in state.items()
                if isinstance(key, str) and key.startswith("encoder.")
            }
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot initialize the pretrained TS2Vec encoder from {path!s}: {error}") from error
