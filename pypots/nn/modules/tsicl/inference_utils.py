"""
Task-agnostic TS-ICL inference plumbing (checkpoint loading, the TSICLNetwork builder,
z-normalization, and context/target grid construction) shared by
``pypots.imputation.tsicl`` and ``pypots.forecasting.tsicl``.

Notes
-----
Official pretrained weights hosted on Hugging Face are subject to the TS-ICL model license.

"""

# Created by Etienne Le Naour <etienne.le-naour@edf.fr>, Tahar Nabil <tahar.nabil@edf.fr>,
# and Adrien Petralia <adrien.petralia@gmail.com>
# License: BSD-3-Clause
#
# Portions of this file are adapted from the following project(s), redistributed under
# their original license terms reproduced below:
#   - TabICL: https://github.com/soda-inria/tabicl
#
# ---- TabICL (https://github.com/soda-inria/tabicl) ----
#
# BSD 3-Clause License
#
# Copyright (c) 2025, Soda team @ Inria
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
import hashlib
import io
import warnings
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from pypots.utils.refusals import refusal

from ....utils.hf_offline import snapshot_revision
from ....utils.logging import logger

# Where the checkpoint's Hydra-style ``_target_`` dotted paths (e.g. "tsicl.model.encoder.PerceiverEncoder")
# originally pointed, remapped to this vendored copy of the architecture.
_TARGET_REMAP = {
    "tsicl.TSICLNetwork": "pypots.nn.modules.tsicl.TSICLNetwork",
    "tsicl.model.network.TSICLNetwork": "pypots.nn.modules.tsicl.TSICLNetwork",
    "tsicl.model.encoder.PerceiverEncoder": "pypots.nn.modules.tsicl.PerceiverEncoder",
    "tsicl.model.icl_learning.ICLearning": "pypots.nn.modules.tsicl.ICLearning",
    "tsicl.model.icl_learning.ICLearningCrossAttn": "pypots.nn.modules.tsicl.ICLearningCrossAttn",
}

HF_REPO_ID = "taharnbl/TS-ICL"

# SHA256 from the official Hugging Face LFS metadata for tsicl-v1.ckpt.
# A fixed digest protects older supported PyTorch versions from arbitrary
# pickle inputs; an official, reviewed provenance is still a trust decision.
_OFFICIAL_CHECKPOINTS = {
    "tsicl-v1.ckpt": "a67ae9f694c2a83cfc8e7ec41745ff4f41a4a76ee2b17172ec3430d8d29da431",
}
_OFFICIAL_REVISION = "19c94031439fb31f36ce395088ee50a6762d3774"

_WEIGHTS_LICENSE_NOTICE = (
    "The official TS-ICL pretrained weights (Hugging Face repo {repo}) are licensed by EDF SA under the "
    "TS-ICL Non-Commercial License, NOT under PyPOTS' BSD-3-Clause license: they may only be used for "
    "non-commercial purposes. Please read https://huggingface.co/{repo} before using them. "
    "For commercial licensing, contact tsicl-contact@edf.fr."
)


def _instantiate(config):
    """Instantiate only the four vendored architecture classes, never arbitrary targets."""
    from .encoder import PerceiverEncoder
    from .icl_learning import ICLearning, ICLearningCrossAttn
    from .network import TSICLNetwork

    allowed = {
        "pypots.nn.modules.tsicl.PerceiverEncoder": PerceiverEncoder,
        "pypots.nn.modules.tsicl.ICLearning": ICLearning,
        "pypots.nn.modules.tsicl.ICLearningCrossAttn": ICLearningCrossAttn,
        "pypots.nn.modules.tsicl.TSICLNetwork": TSICLNetwork,
    }
    if isinstance(config, dict) and "_target_" in config:
        target = config["_target_"]
        if not isinstance(target, str) or _TARGET_REMAP.get(target, target) not in allowed:
            raise ValueError("Unsupported TS-ICL checkpoint architecture target.")
        kwargs = {k: _instantiate(v) for k, v in config.items() if k != "_target_"}
        return allowed[_TARGET_REMAP.get(target, target)](**kwargs)
    if isinstance(config, (list, tuple)):
        return type(config)(_instantiate(v) for v in config)
    if isinstance(config, dict):
        return {k: _instantiate(v) for k, v in config.items()}
    if config is None or type(config) in (str, int, float, bool):
        return config
    raise TypeError("Unsupported TS-ICL checkpoint configuration value.")


def load_tsicl_checkpoint(
    model_path: str | None,
    checkpoint_version: str,
    allow_auto_download: bool = True,
    *,
    trusted_checkpoint: bool = False,
) -> dict:
    """Load a TS-ICL checkpoint from a local path, or the Hugging Face Hub if not found.

    Ported from ``TSICL._load_model`` (credits therein: adapted from the TabICL repo,
    https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_sklearn/regressor.py).
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    destination = None
    filename = checkpoint_version
    if not filename or filename in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError("TS-ICL checkpoint_version must be a filename.")
    if filename not in _OFFICIAL_CHECKPOINTS and trusted_checkpoint is not True:
        raise ValueError("Unpinned TS-ICL checkpoint version requires explicit trusted_checkpoint=True.")

    if model_path is None or not Path(model_path).exists():
        # the official weights are fetched (or reused from the local HF cache): remind their license terms
        logger.warning(f"‼️ {_WEIGHTS_LICENSE_NOTICE.format(repo=HF_REPO_ID)}")

    # Pin the reviewed official release instead of downloading a moving branch.
    hub_kwargs = {"repo_id": HF_REPO_ID, "filename": filename}
    if filename in _OFFICIAL_CHECKPOINTS:
        hub_kwargs["revision"] = _OFFICIAL_REVISION

    if model_path is None:
        try:
            resolved_path = Path(hf_hub_download(**hub_kwargs, local_files_only=True))
        except LocalEntryNotFoundError:
            if not allow_auto_download:
                raise ValueError(
                    f"Checkpoint '{filename}' not cached and automatic download is disabled.\n"
                    f"Set allow_auto_download=True to download the checkpoint from Hugging Face Hub ({HF_REPO_ID})."
                ) from None
            resolved_path = Path(hf_hub_download(**hub_kwargs))
    else:
        resolved_path = Path(model_path)
        if not resolved_path.exists():
            if not allow_auto_download:
                raise ValueError(
                    f"Checkpoint not found at '{resolved_path}' and automatic download is disabled.\n"
                    f"Either provide a valid checkpoint path, or set allow_auto_download=True to download "
                    f"'{filename}' from Hugging Face Hub ({HF_REPO_ID})."
                )
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path = hf_hub_download(**hub_kwargs)
            destination = resolved_path
            resolved_path = Path(cache_path)

    # Load the exact bytes we hash, not a second pathname lookup. The official
    # legacy file is trusted by its fixed digest, not by weights_only alone.
    if not resolved_path.is_file():
        raise FileNotFoundError("TS-ICL checkpoint must be a regular file.")
    data = resolved_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != _OFFICIAL_CHECKPOINTS.get(filename):
        if trusted_checkpoint is not True:
            raise refusal(
                ValueError("TS-ICL checkpoint digest is not recognized; refusing PyTorch deserialization."),
                "ARTIFACT_DIGEST_MISMATCH",
            )
        logger.warning("Loading an explicitly trusted custom TS-ICL checkpoint. Verify its provenance.")
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise TypeError("The checkpoint does not contain a valid model configuration.")
    official = digest == _OFFICIAL_CHECKPOINTS.get(filename)
    from_hub = official or model_path is None or destination is not None
    weight_name = filename if from_hub else resolved_path.name
    checkpoint["_pypots_source"] = [
        {
            "source": "huggingface" if from_hub else "local",
            "identifier": HF_REPO_ID if from_hub else weight_name,
            "revision": _OFFICIAL_REVISION if official else snapshot_revision(resolved_path) if from_hub else None,
            "filename": weight_name,
            "sha256": digest,
            "files": [{"filename": weight_name, "sha256": digest}],
        }
    ]
    if model_path is not None and destination is not None:
        # Do not overwrite a file which appeared during the download.
        with destination.open("xb") as output:
            output.write(data)
    return checkpoint


def build_tsicl_network(checkpoint: dict, state_dict_key: str) -> nn.Module:
    """Build the ``TSICLNetwork`` described by a checkpoint's config and load its weights.

    TS-ICL checkpoints store two separate sets of weights for the same architecture, one
    fine-tuned for imputation (``state_dict_key="imputer"``) and one for forecasting
    (``state_dict_key="forecaster"``), matching the original ``TSICL.imputer`` /
    ``TSICL.forecaster`` pipeline attributes.
    """
    model_config = checkpoint["config"]
    network = _instantiate(model_config)
    if not isinstance(network, nn.Module) or state_dict_key not in ("imputer", "forecaster"):
        raise ValueError("Invalid TS-ICL checkpoint network or state key.")
    if not isinstance(checkpoint.get(state_dict_key), dict):
        raise TypeError(f"Missing TS-ICL checkpoint weights: {state_dict_key}.")
    network.load_state_dict(checkpoint[state_dict_key])
    network.eval()
    return network


class CustomStandardScaler:
    """Per-sample z-normalization, ignoring NaNs. Ported from ``tsicl.utils.scaler``."""

    def __init__(self, dim: int = 1, epsilon: float = 1e-5):
        self.dim = dim
        self.epsilon = epsilon
        self.mean = torch.empty((1,))
        self.std = torch.empty((1,))

    def fit(self, X: torch.Tensor) -> None:
        self.mean = torch.nan_to_num(torch.nanmean(X, dim=self.dim, keepdim=True), nan=0.0)
        scale = torch.nan_to_num((X - self.mean).square().nanmean(dim=self.dim, keepdim=True).sqrt(), nan=1.0)
        self.std = torch.where(scale == 0, self.epsilon, scale)

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mean) / self.std

    def inv_transform(self, X: torch.Tensor) -> torch.Tensor:
        return X * self.std + self.mean


def make_grid(grid_length: int, num_samples: int) -> torch.Tensor:
    """Build a `(num_samples, grid_length, 1)` grid of time coordinates in [0, 1]. Ported from ``tsicl.utils.utils``."""
    grid = torch.linspace(0.0, 1.0, grid_length).float().unsqueeze(0).repeat_interleave(repeats=num_samples, dim=0)
    return grid.unsqueeze(-1)


def complete_nans(X: torch.Tensor, grid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Replace NaNs in `X` by other observed values of the same series (deterministic).

    Ported from ``tsicl.utils.utils``.
    """
    if not torch.isnan(X).any():
        return {"values": X.clone(), "coords": grid.clone()}

    torch.manual_seed(42)
    mask_observed = ~torch.isnan(X[..., 0])  # (N, T)
    X_filled = X[..., 0].clone()
    grid_filled = grid[..., 0].clone()

    for i in range(X_filled.shape[0]):
        valid_indices = torch.where(mask_observed[i])[0]
        invalid_indices = torch.where(~mask_observed[i])[0]
        if valid_indices.numel() > 0 and invalid_indices.numel() > 0:
            replacements = valid_indices[torch.randint(0, valid_indices.numel(), (invalid_indices.numel(),))]
            X_filled[i, invalid_indices] = X[i, replacements, 0]
            grid_filled[i, invalid_indices] = grid[i, replacements, 0]

    return {"values": X_filled.unsqueeze(-1), "coords": grid_filled.unsqueeze(-1)}


def prepare_context_tensors(grid: torch.Tensor, series_c: torch.Tensor) -> dict[str, torch.Tensor]:
    """Build fixed-length context (coords, values) tensors from a batch with a variable number of
    missing points per sample, right-padding the shorter ones with duplicated observed values.
    Ported (covariate-free) from ``tsicl.utils.task_utils.prepare_context_tensors``.
    """
    nb_missing_points = torch.isnan(series_c).sum(1).squeeze()
    if nb_missing_points.ndim == 0:
        nb_missing_points = nb_missing_points.unsqueeze(0)
    max_context_len = int(series_c.shape[1] - min(nb_missing_points))

    list_coords_c, list_series_c = [], []
    for idx in range(len(series_c)):
        sample = series_c[idx].squeeze(-1)
        is_missing_mask = torch.isnan(sample)

        if is_missing_mask.sum() > min(nb_missing_points):
            cur_len = len(sample[~is_missing_mask])
            mis_len = max_context_len - cur_len
            series_i = torch.cat(
                [sample[~is_missing_mask], torch.nan * torch.ones(mis_len).to(sample.device)]
            ).unsqueeze(-1)
            grid_i = torch.cat(
                [grid[idx][~is_missing_mask].squeeze(-1), torch.ones(mis_len).to(sample.device)]
            ).unsqueeze(-1)
            out = complete_nans(series_i[None], grid_i[None])
            series_i, grid_i = out["values"][0], out["coords"][0]
        else:
            series_i, grid_i = series_c[idx][~is_missing_mask], grid[idx][~is_missing_mask]

        list_coords_c.append(grid_i.reshape(-1, 1))
        list_series_c.append(series_i.reshape(-1, 1))

    return {
        "series_c": torch.stack(list_series_c),
        "coords_c": torch.stack(list_coords_c),
    }


def get_quantile_indices(network: nn.Module, quantile_levels: list[float]) -> list[int]:
    """Map requested quantile levels to their index in a TS-ICL network's output head.
    Ported from ``TSICL._get_quantile_indices``."""
    start_quantile = network.tf_icl.start_quantile
    end_quantile = network.tf_icl.end_quantile
    nb_quantiles = network.tf_icl.nb_quantiles
    training_quantile_levels = np.linspace(start_quantile * 100, end_quantile * 100, nb_quantiles).tolist()

    requested = [100 * x for x in quantile_levels]
    if not set(requested).issubset(training_quantile_levels):
        raise ValueError(f"quantile_levels={quantile_levels} must be a subset of TS-ICL's trained quantiles.")
    return [training_quantile_levels.index(q) for q in requested]


def fetch_X(data: dict | str, file_type: str = "hdf5") -> np.ndarray:
    """Load the ``X`` array from a PyPOTS dict/H5-file dataset, as both ``TSICL`` model
    classes (imputation and forecasting) expect it: shape `(n_samples, n_steps, n_features)`,
    NaNs allowed.
    """
    if isinstance(data, str):
        with h5py.File(data, "r") as f:
            X = f["X"][:]
    else:
        X = data["X"]
    if isinstance(X, list):
        X = np.asarray(X)
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    assert len(X.shape) == 3, (
        f"Input X should have 3 dimensions [n_samples, n_steps, n_features], but the actual shape of X: {X.shape}"
    )
    return X


def resolve_quantile_selection(
    network: nn.Module,
    point_estimator: str,
    quantile_levels: list[float] | None,
) -> tuple[list[int], int | None, str]:
    """Resolve the requested quantile levels to indices in the network's output head, and
    fall back from ``'median'`` to ``'mean'`` if 0.5 wasn't requested (there'd be no median
    to report).
    """
    quantile_levels = quantile_levels or [0.1, 0.3, 0.5, 0.7, 0.9]
    quantile_indices = get_quantile_indices(network, quantile_levels)
    median_idx = quantile_levels.index(0.5) if 0.5 in quantile_levels else None
    if point_estimator == "median" and median_idx is None:
        warnings.warn(
            f"Point estimator is `median` but `0.5` not in `quantile_levels`={quantile_levels}, "
            "switch to `mean` estimator instead",
            stacklevel=2,
        )
        point_estimator = "mean"
    return quantile_indices, median_idx, point_estimator


def flatten_channel_independent(X: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Flatten a `(n_samples, n_steps, n_features)` array into `(n_samples * n_features,
    n_steps)`, one row per univariate series (TS-ICL models one series at a time; see the
    channel-independence note in ``TSICL``'s docstring).
    """
    n_samples, n_steps, n_features = X.shape
    flat = X.astype(np.float32).transpose(0, 2, 1).reshape(n_samples * n_features, n_steps)
    return flat, n_samples, n_features


def unflatten_channel_independent(out: np.ndarray, n_samples: int, n_features: int) -> np.ndarray:
    """Undo :func:`flatten_channel_independent`, folding the per-series rows of `out`
    `(n_samples * n_features, output_len)` back into `(n_samples, output_len, n_features)`.
    """
    output_len = out.shape[1]
    return out.reshape(n_samples, n_features, output_len).transpose(0, 2, 1)


def nan_row_fallback(out: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Safety net: fall back to the per-row mean of the observed part of `flat` (or 0 if
    the whole row is missing) wherever `out` still holds NaN, e.g. for rows with too few
    observed points to condition the model on.
    """
    if np.isfinite(out).all():
        return out
    with warnings.catch_warnings():
        # nanmean on an all-NaN row (fully-missing series) warns; nan_to_num handles it
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        row_fallback = np.nan_to_num(
            np.nanmean(np.where(np.isfinite(flat), flat, np.nan), axis=1, keepdims=True), nan=0.0
        )
    return np.where(np.isfinite(out), out, row_fallback)


def run_batched_point_estimate(
    flat: np.ndarray,
    output_len: int,
    batch_size: int,
    device: torch.device,
    quantile_indices: list[int],
    point_estimator: str,
    median_idx: int | None,
    predict_batch_fn: Callable[[torch.Tensor], torch.Tensor],
) -> np.ndarray:
    """Run `predict_batch_fn` batch-wise over `flat` (`n_series, n_steps`, one univariate
    series per row) and extract the requested point estimate from its predicted quantiles.

    This is the batching/point-estimate harness shared by ``impute_with_tsicl`` and
    ``forecast_with_tsicl``; the per-batch TS-ICL forward pass itself (context/target grid
    construction, single-pass vs. autoregressive rollout) is task-specific and supplied by
    the caller as `predict_batch_fn`, which takes a `(bs, n_steps, 1)` context tensor and
    returns its predicted quantiles of shape `(bs, output_len, num_quantiles)`.
    """
    out = np.full((flat.shape[0], output_len), np.nan, dtype=np.float32)
    for start in range(0, len(flat), batch_size):
        rows = np.arange(start, min(start + batch_size, len(flat)))
        # fully-missing series give the model no context to condition on (a batch made only of them
        # would leave it with zero-length inputs), so they're skipped and left as NaN for
        # `nan_row_fallback` to fill; the other series of the batch are unaffected by this
        rows = rows[np.isfinite(flat[rows]).any(axis=1)]
        if len(rows) == 0:
            continue
        series_c = torch.tensor(flat[rows], dtype=torch.float32, device=device).unsqueeze(-1)

        with torch.no_grad():
            quantiles = predict_batch_fn(series_c)[..., quantile_indices]

        if point_estimator == "median":
            point = quantiles[..., median_idx : median_idx + 1]
        else:
            point = quantiles.mean(-1, keepdim=True)
        out[rows] = point.squeeze(-1).cpu().numpy()

    return out


def resolve_inference_device(device: torch.device | list[torch.device]) -> torch.device:
    """Pick the single device TS-ICL inference runs on. A list of devices (PyPOTS' multi-GPU
    training setup) is not supported for this zero-shot model: inference then runs on the first one.
    """
    if isinstance(device, list):
        logger.warning(
            f"‼️ TS-ICL is zero-shot and doesn't support parallel inference on multiple devices, "
            f"running on the first given device {device[0]} only."
        )
        return device[0]
    return device
