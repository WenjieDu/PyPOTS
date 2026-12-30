"""Reference LIFTS joint-training and checkpoint policy (lambda_enc=0).

This port follows the default joint-training path of LIFTSImputer.fit at
revision dd03fd1ae1cf426251dc434c4dd3ba323f2e1d40. The public fit method
delegates to the underlying FBIImputer.fit implementation.

Public entry point:
https://github.com/sanyouwu/lifts-open-source/blob/dd03fd1ae1cf426251dc434c4dd3ba323f2e1d40/src/lifts/api.py#L293-L301
Underlying training loop:
https://github.com/sanyouwu/lifts-open-source/blob/dd03fd1ae1cf426251dc434c4dd3ba323f2e1d40/src/baselines/fbi_wrapper.py#L343

Checkpoint selection uses the training joint loss.
"""

# Copyright (c) 2026 LIFTS contributors
# Created by Sanyou Wu <sw4180@cumc.columbia.edu>
# License: BSD-3-Clause

import numpy as np
import torch

from ....utils.logging import logger
from ....utils.training_record import cpu_model_state, epoch_loss_values


def reference_parameter_order(backbone):
    """Use the exact parameter ordering of the original single Adam optimizer."""
    return [
        parameter
        for name in (
            "transition_g",
            "out_fx",
            "out_fo",
            "noise_processor",
            "encoder_h",
            "backward_transition_q",
            "decoder_u",
        )
        for parameter in getattr(backbone, name).parameters()
    ]


def reference_batch_losses(core, inputs):
    """Compute the joint objective, with one result per replica for DataParallel."""
    X, mask = inputs["X"], inputs["missing_mask"]
    keep = inputs.get("self_mask_keep")
    loss, forecast_loss, self_mask_loss = core.backbone.joint_loss(
        X,
        mask,
        core.self_mask_rate,
        core.self_mask_weight,
        core.mask_weight,
        core.n_sampling_times_train,
        self_mask_keep=keep,
        has_self_mask_targets=inputs.get("has_self_mask_targets"),
    )
    losses = {"loss": loss, "forecast_loss": forecast_loss, "self_mask_loss": self_mask_loss}
    if keep is not None:
        losses = {name: value.unsqueeze(0) for name, value in losses.items()}
        losses["batch_size"] = X.new_full((1,), X.shape[0], dtype=torch.long)
    return losses


class ReferenceTrainingMixin:
    """Keep PyPOTS data/API contracts and the original LIFTS training policy."""

    def _train_model(self, train_dataloader, val_dataloader=None):
        if val_dataloader is not None:
            logger.info(
                "LIFTS follows the original training-loss checkpoint policy; "
                "validation data do not select checkpoints or consume sampling RNG."
            )
        if self.original_patience >= 0:
            logger.info("LIFTS follows the original full-epoch schedule; patience does not stop training.")
        self.best_model_dict = None
        self.best_loss = float("inf")
        self.best_epoch = -1
        self.training_history_ = []
        self.training_time_exceeded = False
        data_parallel = isinstance(self.model, torch.nn.DataParallel)
        lowest = (float("inf"), -1, None, None)
        with self._training_record(
            train_dataloader,
            val_dataloader,
            lower_better=True,
            monitor=("training", "joint_loss"),
            early_stopping=False,
        ) as record:
            for epoch in range(self.epochs):
                record.start_epoch()
                self.model.train()
                totals, forecasts, imputations = [], [], []
                for data in train_dataloader:
                    inputs = self._assemble_input_for_training(data)
                    if data_parallel:
                        # The reference enables self-masking for the entire batch if
                        # any observed entry was held out, even across replicas.
                        mask = inputs["missing_mask"].transpose(1, 2).contiguous().transpose(1, 2)
                        keep = (torch.rand_like(mask) > self.self_mask_rate).to(mask.dtype)
                        inputs["self_mask_keep"] = keep
                        inputs["has_self_mask_targets"] = bool((mask * (1 - keep)).any())
                    self.optimizer.zero_grad()
                    results = self.model(inputs, calc_criterion=True)
                    if data_parallel:
                        counts = results.pop("batch_size")
                        weights = counts / counts.sum()
                        results = {name: (value * weights).sum() for name, value in results.items()}
                    loss = results["loss"]
                    loss.backward()
                    self.optimizer.step()
                    totals.append(loss.detach())
                    forecasts.append(results["forecast_loss"].detach())
                    imputations.append(results["self_mask_loss"].detach())
                    record.step(results)
                self.optimizer.finish_epoch()
                totals, forecasts, imputations = epoch_loss_values(totals, forecasts, imputations)
                mean_loss = float(np.mean(totals))
                # The reference makes zero-based epoch total_loops // 4 eligible.
                eligible = epoch >= self.epochs // 4
                stop = self._finish_training_epoch(
                    record,
                    epoch + 1,
                    mean_loss,
                    improved=lambda metric, eligible=eligible: eligible and metric < self.best_loss,
                    saving_name=f"LIFTS_epoch{epoch + 1}_joint_loss{mean_loss:.6f}",
                    require_finite=True,
                )
                snapshot = record.snapshot
                selection_metric = snapshot["metrics"]["selection_metric"]
                self.training_history_.append(
                    {
                        "epoch": epoch + 1,
                        "joint_loss": mean_loss,
                        "forecast_loss": float(np.mean(forecasts)),
                        "self_mask_loss": float(np.mean(imputations)),
                        "checkpoint_eligible": eligible,
                        "selected": snapshot["is_best"],
                    }
                )
                if self.verbose:
                    logger.info(
                        f"LIFTS epoch {epoch + 1:03d}/{self.epochs}: joint loss {mean_loss:.6f}; "
                        f"best epoch {self.best_epoch}"
                    )
                if (
                    self.training_time_limit is not None
                    and self.best_model_dict is None
                    and selection_metric < lowest[0]
                ):
                    lowest = (selection_metric, epoch + 1, cpu_model_state(self.model), snapshot)
                if stop:
                    if self.best_model_dict is None:
                        logger.warning(
                            "The time limit ended LIFTS training before its first eligible checkpoint epoch; "
                            "keeping the lowest-loss epoch so far instead."
                        )
                        self.best_loss, self.best_epoch, self.best_model_dict, fallback = lowest
                        record.select(fallback)
                    break
            if self.best_model_dict is None:
                raise ValueError("No eligible LIFTS checkpoint was produced.")
