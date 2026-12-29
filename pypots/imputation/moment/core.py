"""
The core wrapper assembles the submodules of MOMENT imputation model
and takes over the forward progress of the algorithm.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.modules import ModelCore
from ...nn.modules.loss import Criterion
from ...nn.modules.moment import MOMENT_CHECKPOINTS, BackboneMOMENT, CheckpointMOMENT
from ...nn.modules.saits import ChannelwiseSaitsEmbedding
from ...utils.logging import logger


class _MOMENT(ModelCore):
    def __init__(
        self,
        n_steps: int,
        n_features: int,
        transformer_backbone: str,
        transformer_type: str,
        patch_size: int,
        patch_stride: int,
        d_model: int,
        d_ffn: int,
        dropout: float,
        head_dropout: float,
        finetuning_mode: str,
        revin_affine: bool,
        add_positional_embedding: bool,
        value_embedding_bias: bool,
        orth_gain: float,
        mask_ratio: float,
        device: str,
        training_loss: Criterion,
        validation_metric: Criterion,
    ):
        super().__init__()
        self.n_steps = n_steps
        self.training_loss = training_loss
        if validation_metric.__class__.__name__ == "Criterion":
            # in this case, we need validation_metric.lower_better in _train_model() so only pass Criterion()
            # we use training_loss as validation_metric for concrete calculation process
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

        if transformer_backbone in MOMENT_CHECKPOINTS:
            logger.info(
                f"Loading the {transformer_backbone} checkpoint: its context length, patch size and encoder "
                "dimensions replace the architecture arguments of this model."
            )
            self.backbone = CheckpointMOMENT.from_pretrained(
                transformer_backbone,
                head_dropout=head_dropout,
                finetuning_mode=finetuning_mode,
            )
            self.mask_ratio = mask_ratio
            return

        configs = {
            "task_name": "pre-training",
            "seq_len": n_steps,
            "patch_len": patch_size,
            "patch_stride_len": patch_stride,
            "revin_affine": revin_affine,
            "d_model": d_model,
            "d_ff": d_ffn,
            "dropout": dropout,
            "head_dropout": head_dropout,
            "add_positional_embedding": add_positional_embedding,
            "value_embedding_bias": value_embedding_bias,
            "orth_gain": orth_gain,
            "mask_ratio": mask_ratio,
            "device": device,
            "transformer_backbone": transformer_backbone,
            "transformer_type": transformer_type,
            "finetuning_mode": finetuning_mode,
            "debug": True,
        }
        self.backbone = BackboneMOMENT(configs)

        if finetuning_mode == "linear-probing":
            for name, param in self.backbone.named_parameters():
                if not name.startswith("head"):
                    param.requires_grad = False

        self.saits_embedding = ChannelwiseSaitsEmbedding(n_features)

    def forward(
        self,
        inputs: dict,
        calc_criterion: bool = False,
    ) -> dict:
        X, missing_mask = inputs["X"], inputs["missing_mask"]

        from_checkpoint = isinstance(self.backbone, CheckpointMOMENT)
        if from_checkpoint:
            if self.training and calc_criterion:
                X = inputs["X_ori"]
                observed = missing_mask.bool() | inputs["indicating_mask"].bool()
                missing_mask = self.backbone.mask_observations(observed, self.mask_ratio)
                hidden_observed = observed & ~missing_mask
                missing_mask = missing_mask.to(X.dtype)
            reconstruction = self.backbone(X, missing_mask)
        else:
            input_X = self.saits_embedding(X, missing_mask)
            batch_size = X.shape[0]
            input_mask = torch.ones([batch_size, self.n_steps], device=X.device)
            input_X = input_X.permute(0, 2, 1)

            # hiding patches is part of training only; for imputation the network sees all of the input
            mask = input_mask
            if self.training:
                mask = self.backbone.mask_generator.generate_mask(x=input_X, input_mask=input_mask).to(X.device)

            # MOMENT backbone processing
            reconstruction = self.backbone(input_X, input_mask=input_mask, mask=mask).reconstruction
            reconstruction = reconstruction.permute(0, 2, 1)

        # replace the observed part with values from X
        imputed_data = missing_mask * X + (1 - missing_mask) * reconstruction

        # ensemble the results as a dictionary for return
        results = {
            "imputation": imputed_data,
            "reconstruction": reconstruction,
        }

        if calc_criterion:
            if self.training:  # if in the training mode (the training stage), return loss result from training_loss
                # `loss` is always the item for backward propagating to update the model
                # the target is what the network did not see: values hidden one by one or with their patch
                if from_checkpoint:
                    loss_mask = hidden_observed
                else:
                    loss_mask = inputs["indicating_mask"] + missing_mask * (1 - mask).unsqueeze(-1)
                loss = self.training_loss(reconstruction, inputs["X_ori"], loss_mask)
                results["loss"] = loss
            else:  # if in the eval mode (the validation stage), return metric result from validation_metric
                X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
                results["metric"] = self.validation_metric(reconstruction, X_ori, indicating_mask)

        return results
