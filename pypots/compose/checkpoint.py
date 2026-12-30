"""Read tensor-only PyPOTS checkpoints for composition."""

from pypots.utils.refusals import refusal

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause
from ..utils.checkpoint import load_checkpoint


def read_weights(path):
    """Return a plain-metadata view of a safe PyPOTS model artifact and its state dictionary.

    The view keeps the fields composition relies on (``model_class`` and ``hyperparameters``), read from the validated
    artifact metadata. Legacy pickle checkpoints are refused; re-save them with ``BaseModel.load(...,
    trusted_legacy=True)`` and ``save()`` first.
    """
    checkpoint = load_checkpoint(path)
    model = checkpoint["metadata"]["model"]
    state = checkpoint["model_state_dict"]
    return {"model_class": model["name"], "hyperparameters": model["hyperparameters"]}, dict(state)


def initialize_ts2vec(encoder, path, n_layers):
    """Initialize a TS2Vec encoder using a representation or classification checkpoint."""
    try:
        checkpoint, state = read_weights(path)
        metadata = checkpoint.get("hyperparameters")
        if checkpoint.get("model_class") != "TS2Vec" or not isinstance(metadata, dict):
            raise refusal(
                ValueError("Save a TS2Vec representation or classification model as the pretrained source."),
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "pretrained", "check": "model_kind"},
            )
        expected = {
            "n_features": encoder.n_features,
            "n_output_dims": encoder.n_pred_features,
            "d_hidden": encoder.d_hidden,
            "n_layers": n_layers,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise refusal(
                    ValueError(f"TS2Vec checkpoint {key} is {metadata.get(key)!r}; the stage expects {value}."),
                    "CONFIGURATION_INVALID",
                    variant="correct",
                    details={"field": "pretrained", "check": "model_parameters"},
                )
        encoder.load_state_dict(
            {
                key.removeprefix("encoder."): tensor
                for key, tensor in state.items()
                if isinstance(key, str) and key.startswith("encoder.")
            }
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot initialize the pretrained TS2Vec encoder from {path!s}: {error}") from error
