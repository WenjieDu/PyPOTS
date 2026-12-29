"""Implementation of pypots.forecasting.micn.core."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch import nn

from ...nn.modules.loss import Criterion
from ...nn.modules.micn import BackboneMICN, MultiScaleDecomposition
from ...nn.modules.saits import SaitsEmbedding


class _MICN(nn.Module):
    def __init__(
        self,
        n_layers,
        n_steps,
        n_features,
        n_pred_steps,
        n_pred_features,
        d_model: int,
        dropout: float,
        conv_kernel: list,
        training_loss: Criterion,
        validation_metric: Criterion,
    ):
        super().__init__()

        self.seq_len = n_steps
        self.pred_len = n_pred_steps
        self.n_pred_features = n_pred_features
        self.n_layers = n_layers
        self.training_loss = training_loss
        if validation_metric.__class__.__name__ == "Criterion":
            # in this case, we need validation_metric.lower_better in _train_model() so only pass Criterion()
            # we use training_loss as validation_metric for concrete calculation process
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

        self.saits_embedding = SaitsEmbedding(
            n_features * 2,
            d_model,
            with_pos=True,
            n_max_steps=n_steps + n_pred_steps,
            dropout=dropout,
        )

        self.decomp_multi = MultiScaleDecomposition(BackboneMICN.decomposition_kernels(conv_kernel))
        # trend prediction by linear regression over time (MICN-regre), starting from the mean of the window
        self.trend_regression = nn.Linear(n_steps, n_pred_steps)
        nn.init.constant_(self.trend_regression.weight, 1 / n_pred_steps)
        self.backbone = BackboneMICN(
            n_steps + n_pred_steps,
            n_features,  # as in the original, the seasonal output matches the trend's channels
            n_layers,
            d_model,
            conv_kernel,
            dropout,
        )

    def forward(
        self,
        inputs: dict,
        calc_criterion: bool = False,
    ) -> dict:
        X, missing_mask = inputs["X"], inputs["missing_mask"]

        seasonal_init, trend_init = self.decomp_multi(X)
        trend = self.trend_regression(trend_init.permute(0, 2, 1)).permute(0, 2, 1)

        # zeros stand for the horizon, marked as unobserved
        placeholder = X.new_zeros(X.shape[0], self.pred_len, X.shape[2])
        enc_out = self.saits_embedding(
            torch.cat([seasonal_init, placeholder], dim=1), torch.cat([missing_mask, placeholder], dim=1)
        )

        # MICN processing
        seasonal = self.backbone(enc_out)[:, -self.pred_len :]

        # the original design forecasts every channel; X_pred holds the first n_pred_features of them (targets first)
        forecasting_result = (seasonal + trend)[..., : self.n_pred_features]

        results = {
            "forecasting": forecasting_result,
        }

        if calc_criterion:
            X_pred, X_pred_missing_mask = inputs["X_pred"], inputs["X_pred_missing_mask"]
            if self.training:  # if in the training mode (the training stage), return loss result from training_loss
                # `loss` is always the item for backward propagating to update the model
                results["loss"] = self.training_loss(X_pred, forecasting_result, X_pred_missing_mask)
            else:  # if in the eval mode (the validation stage), return metric result from validation_metric
                results["metric"] = self.validation_metric(X_pred, forecasting_result, X_pred_missing_mask)

        return results
