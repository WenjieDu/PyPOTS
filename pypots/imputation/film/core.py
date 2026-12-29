"""
The core wrapper assembles the submodules of FiLM imputation model
and takes over the forward progress of the algorithm.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from ...nn.functional import nonstationary_denorm, nonstationary_norm
from ...nn.modules import ModelCore
from ...nn.modules.film import BackboneFiLM
from ...nn.modules.loss import Criterion
from ...nn.modules.saits import ChannelwiseSaitsEmbedding, SaitsLoss


class _FiLM(ModelCore):
    def __init__(
        self,
        n_steps,
        n_features,
        window_size,
        multiscale,
        modes1,
        ratio,
        mode_type,
        ORT_weight: float,
        MIT_weight: float,
        apply_nonstationary_norm: bool,
        training_loss: Criterion,
        validation_metric: Criterion,
    ):
        super().__init__()

        self.apply_nonstationary_norm = apply_nonstationary_norm

        self.saits_embedding = ChannelwiseSaitsEmbedding(n_features)
        self.backbone = BackboneFiLM(
            n_steps,
            n_features,
            n_steps,
            window_size,
            multiscale,
            modes1,
            ratio,
            mode_type,
        )

        # apply SAITS loss function to FILM on the imputation task
        self.training_loss = SaitsLoss(ORT_weight, MIT_weight, training_loss)
        if validation_metric.__class__.__name__ == "Criterion":
            # in this case, we need validation_metric.lower_better in _train_model() so only pass Criterion()
            # we use training_loss as validation_metric for concrete calculation process
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

    def forward(
        self,
        inputs: dict,
        calc_criterion: bool = False,
    ) -> dict:
        X, missing_mask = inputs["X"], inputs["missing_mask"]

        input_X = X
        if self.apply_nonstationary_norm:
            input_X, means, stdev = nonstationary_norm(X, missing_mask)

        # Give the backbone the observation mask without mixing input channels.
        X_embedding = self.saits_embedding(input_X, missing_mask)

        # FiLM processing
        reconstruction = self.backbone(X_embedding)

        if self.apply_nonstationary_norm:
            reconstruction = nonstationary_denorm(reconstruction, means, stdev)

        imputed_data = missing_mask * X + (1 - missing_mask) * reconstruction
        results = {
            "imputation": imputed_data,
            "reconstruction": reconstruction,
        }

        if calc_criterion:
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
            if self.training:  # if in the training mode (the training stage), return loss result from training_loss
                # `loss` is always the item for backward propagating to update the model
                loss, ORT_loss, MIT_loss = self.training_loss(reconstruction, X_ori, missing_mask, indicating_mask)
                results["ORT_loss"] = ORT_loss
                results["MIT_loss"] = MIT_loss
                # `loss` is always the item for backward propagating to update the model
                results["loss"] = loss
            else:  # if in the eval mode (the validation stage), return metric result from validation_metric
                results["metric"] = self.validation_metric(reconstruction, X_ori, indicating_mask)

        return results
