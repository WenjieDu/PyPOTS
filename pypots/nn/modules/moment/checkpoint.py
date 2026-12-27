"""
Pretrained MOMENT-1 checkpoints with their time-series modules, as loaded by the official MOMENTPipeline.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ....utils.hf_offline import snapshot_revision, weight_file_digest
from ..transformer import PositionalEncoding
from .masking import Masking
from .modules import ForecastingHead, PatchEmbedding, Patching, PretrainHead, RevIN

MOMENT_CHECKPOINTS = ("AutonLab/MOMENT-1-small", "AutonLab/MOMENT-1-base", "AutonLab/MOMENT-1-large")


class CheckpointMOMENT(nn.Module):
    """Run the original MOMENT encoder on independently folded time-series channels."""

    def __init__(self, config: dict, head_dropout: float = 0.1):
        super().__init__()
        from transformers import T5Config, T5EncoderModel

        self.seq_len = config["seq_len"]
        self.patch_size = config["patch_len"]
        if self.patch_size != config["patch_stride_len"] or self.seq_len % self.patch_size:
            raise ValueError("MOMENT requires non-overlapping patches that divide the checkpoint context.")
        t5_config = T5Config.from_dict(config["t5_config"])
        self.d_model = t5_config.d_model
        self.normalizer = RevIN(num_features=1)
        self.tokenizer = Patching(self.patch_size, self.patch_size)
        self.patch_embedding = PatchEmbedding(
            d_model=self.d_model,
            seq_len=self.seq_len,
            patch_size=self.patch_size,
            patch_stride=self.patch_size,
            dropout=config.get("patch_dropout", 0.1),
            add_positional_embedding=True,
        )
        self.patch_embedding.position_embedding = PositionalEncoding(self.d_model, n_positions=5000)
        self.encoder = T5EncoderModel(t5_config).get_encoder()
        self.head = PretrainHead(self.d_model, self.patch_size, head_dropout)
        self.forecast_horizon = None

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str = MOMENT_CHECKPOINTS[0],
        *,
        forecast_horizon: int | None = None,
        head_dropout: float = 0.1,
        finetuning_mode: str = "linear-probing",
    ):
        """Load a MOMENT-1 checkpoint strictly, then select the task head.

        Set ``HF_HUB_OFFLINE=1`` to use only the local Hugging Face cache.
        """
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        if checkpoint not in MOMENT_CHECKPOINTS:
            raise ValueError(f"Unknown MOMENT checkpoint {checkpoint!r}; choose one of {MOMENT_CHECKPOINTS}.")
        if finetuning_mode not in {"linear-probing", "end-to-end", "zero-shot"}:
            raise ValueError(f"Unsupported MOMENT fine-tuning mode {finetuning_mode!r}.")
        if forecast_horizon is not None and finetuning_mode == "zero-shot":
            raise ValueError("The pretrained reconstruction head does not provide a trained forecasting head.")
        snapshot = Path(snapshot_download(checkpoint, allow_patterns=["config.json", "model.safetensors"]))
        config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        model = cls(config, head_dropout=head_dropout)
        weights = snapshot / "model.safetensors"
        state = load_file(weights)
        model._artifact_pretrained_sources = [
            {
                "source": "huggingface",
                "identifier": checkpoint,
                "revision": snapshot_revision(snapshot),
                "files": [{"filename": weights.name, "sha256": weight_file_digest(weights)}],
            }
        ]
        state["patch_embedding.position_embedding.pos_table"] = state.pop("patch_embedding.position_embedding.pe")
        model.load_state_dict(state, strict=True)
        # The time-series patch embeddings bypass T5's language token lookup.
        model.encoder.embed_tokens.requires_grad_(False)
        if forecast_horizon is not None:
            model.forecast_horizon = forecast_horizon
            head_width = (model.seq_len // model.patch_size) * model.d_model
            model.head = ForecastingHead(head_width, forecast_horizon, head_dropout)
        if finetuning_mode == "linear-probing":
            model.patch_embedding.requires_grad_(False)
            model.encoder.requires_grad_(False)
        elif finetuning_mode == "zero-shot":
            model.requires_grad_(False)
        return model

    def mask_observations(self, observations: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        """Retain randomly selected complete patches in each observed channel."""
        batch, steps, channels = observations.shape
        if not 0 < steps <= self.seq_len:
            raise ValueError(f"MOMENT expects between 1 and {self.seq_len} history steps; got {steps}.")
        folded = observations.transpose(1, 2).reshape(batch * channels, steps)
        padded = F.pad(folded, (self.seq_len - steps, 0))
        masking = Masking(mask_ratio=mask_ratio, patch_size=self.patch_size)
        retained = masking.generate_mask(padded.unsqueeze(1), input_mask=padded)
        return retained[:, -steps:].reshape(batch, channels, steps).transpose(1, 2).bool()

    def forward(self, X: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = X.shape
        if not 0 < steps <= self.seq_len:
            raise ValueError(f"MOMENT expects between 1 and {self.seq_len} history steps; got {steps}.")
        forecasting = self.forecast_horizon is not None
        left_pad = (self.seq_len - steps, 0)
        observed = missing_mask.transpose(1, 2).reshape(batch * channels, steps).bool()
        values = X.transpose(1, 2).reshape(batch * channels, 1, steps)
        values = F.pad(values.masked_fill(~observed.unsqueeze(1), torch.nan if forecasting else 0), left_pad)
        input_mask = F.pad(torch.ones_like(observed), left_pad)
        observed = F.pad(observed, left_pad)

        # Forecasting uses RevIN's NaN handling; reconstruction masks entire patches and can attend to them.
        normalized = self.normalizer(values, mode="norm", mask=input_mask if forecasting else observed)
        patches = self.tokenizer(normalized.nan_to_num(nan=0, posinf=0, neginf=0))
        patch_mask = torch.ones_like(input_mask) if forecasting else observed
        embedded = self.patch_embedding(patches, mask=patch_mask).squeeze(1)
        attention = Masking.convert_seq_to_patch_view(input_mask, self.patch_size)
        encoded = self.encoder(inputs_embeds=embedded, attention_mask=attention).last_hidden_state
        prediction = self.head(encoded.unsqueeze(1))

        # A channel with no observations has no RevIN statistics.
        mean = self.normalizer.mean.nan_to_num(nan=0)
        scale = self.normalizer.stdev.nan_to_num(nan=1)
        prediction = prediction * scale + mean
        if not forecasting:
            prediction = prediction[..., -steps:]
        return prediction.reshape(batch, channels, -1).transpose(1, 2)
