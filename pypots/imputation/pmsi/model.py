"""
The implementation of Periodic Multi-Scale Imputation (PMSI) for the partially-observed time-series imputation task.
"""

# Created by Edan Shahmoon and PMSI Contributors
# License: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence

import h5py
import numpy as np
import torch

from ...utils.logging import logger
from ..base import BaseImputer
from .core import _PMSI, SUPPORTED_LIKELIHOODS


def _load_input_set(data_set: dict | str, file_type: str = "hdf5", include_ori: bool = False) -> tuple:
    if isinstance(data_set, str):
        if file_type != "hdf5":
            raise ValueError(f"Unsupported file_type '{file_type}'. Only 'hdf5' is supported.")
        with h5py.File(data_set, "r") as fh:
            X = fh["X"][:]
            X_ori = fh["X_ori"][:] if include_ori and "X_ori" in fh else None
        return X, X_ori
    if isinstance(data_set, dict):
        return data_set["X"], data_set.get("X_ori") if include_ori else None
    raise TypeError(f"Expected dict or file path string, got {type(data_set)}.")


def _to_numpy_3d(X) -> np.ndarray:
    arr = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    assert arr.ndim == 3, (
        f"Input X should have 3 dimensions [n_samples, n_steps, n_features], but got shape {arr.shape}"
    )
    if np.any(np.isinf(arr)):
        raise ValueError("Input X contains +/-inf values, which are not supported.")
    return arr.astype(np.float64, copy=False)


class PMSI(BaseImputer):
    """Periodic Multi-Scale Imputation (PMSI) model.

    Implements the four-stage PMSI framework from:

    > Ling, Y., Shahmoon, E., Brandeau, M. L., & Yamin, D. (2026). *Missing data
    > imputation for wearable time series*. Scientific Reports.
    > DOI: ``10.1038/s41598-026-71659-z``.

    Stage mapping to the paper (*Methods — Periodic Multi-Scale Imputation*):

    1. **Periodicity discovery** (*Methods — Periodicity discovery*): Identifies dominant
       periodicities in missingness patterns and observations using the paper's DFT after
       per-series mean imputation, with linear detrending before the DFT (for observation
       series with ``n_steps >= 12``) and averaging spectral magnitudes instead of power.
    2. **Multi-scale kernel imputation** (*Methods — Multi-scale periodic kernel imputation*):
       Applies separable Gaussian kernels over true 1D periodic offsets, reflecting any
       out-of-bounds shifts only at the start and end of the full series (consistent across
       both nested and non-nested periods).
    3. **Missingness mechanism modeling** (*Methods — Eq. (1)*): Fits a Bernoulli-AIC
       missingness model to generate realistic synthetic masks when ``val_set`` does not
       provide ``X_ori`` (skipped automatically when ``val_set`` has ``X_ori``).
    4. **Bandwidth and scale selection** (*Methods — Eq. (4)*): Uses greedy forward
       two-layer AIC minimization across periodic dimensions and kernel standard deviations
       (Gaussian AIC by default).

    Note
    ----
    For fair benchmark comparisons against the paper, the optional extensions
    ``detrend_mode`` (period-scale residual detrending) and ``cross_feature`` (AIC-gated
    Ridge cross-feature residual coupling) both default to ``"none"`` in PyPOTS. Users who
    want the standalone ``pmsi`` package's production defaults can pass
    ``detrend_mode="auto", cross_feature="auto"``.

    Fitted parameters (periods, kernel widths, cohort means, and optional extension
    weights) are stored strictly as registered ``torch.Tensor`` buffers for PyPOTS
    ``safetensors`` checkpoint compatibility.

    Parameters
    ----------
    max_periods :
        Maximum number of observation periodicities discovered via spectral analysis.
    max_mask_periods :
        Maximum number of missingness-mechanism periodicities discovered via spectral analysis.
    candidate_periods :
        Optional explicit candidate periodicities for observations.
    mask_candidate_periods :
        Optional explicit candidate periodicities for the missingness mechanism.
    kernel_size :
        Odd Gaussian kernel window size (scalar or per-dimension sequence).
    boundary :
        Boundary padding mode, either ``"reflect"`` or ``"nearest"``.
    likelihood :
        AIC likelihood criterion. ``"gaussian"`` matches Paper Eq. (4) for continuous
        observations and ``"bernoulli"`` matches Paper Eq. (1) for binary data;
        ``"laplace"``, ``"poisson"``, and ``"negative_binomial"`` are modular extensions.
    mask_strategy :
        Synthetic mask sampling strategy (``"model"``, ``"empirical"``, or ``"hybrid"``).
    gap_fallback :
        *Extension beyond the original paper's main text.* Fallback strategy when a
        contiguous gap exceeds the kernel support: ``"iterative"`` (default; runs
        progressive masked-convolution dilation followed by linear interpolation and mean
        fallback) or ``"mean"`` (jumps directly to per-series / cohort mean fallback).
    feature_mode :
        Multivariate mode: ``"independent"`` (per feature) or ``"shared"`` (pooled).
    detrend_mode :
        *Extension beyond the original paper.* Period-scale local residual detrending
        before periodic convolution: ``"none"`` (paper default), ``"auto"`` (AIC-selected
        per feature), or ``"residual"`` (always detrend when a period is selected).
    cross_feature :
        *Extension beyond the original paper.* Multivariate cross-feature Ridge residual
        coupling across correlated features when ``n_features > 1``: ``"none"`` (paper
        default), ``"auto"`` (entity-CV AIC-gated Ridge), or ``"ridge"`` (always apply).
    n_jobs :
        Number of worker threads used when fitting independent features in parallel
        (``1`` for sequential execution, ``-1`` to use all available CPU cores).
    sigma_bounds :
        Search bounds ``(min_sigma, max_sigma)`` for Gaussian kernel standard deviations.
    max_evals :
        Maximum optimization evaluations per dimensionality.
    n_mask_replicates :
        Number of synthetic mask replicates evaluated per AIC step.
    max_fit_samples :
        Maximum training samples subsampled per feature during calibration.
    min_prominence_ratio :
        Spectral SNR threshold for automatic periodicity discovery.
    seed :
        Random seed.
    device :
        Device argument kept for PyPOTS ``BaseImputer`` API consistency.
    saving_path :
        Directory for saving model checkpoints.
    model_saving_strategy :
        Checkpoint saving strategy, one of ``[None, "best", "better", "all"]``.
    verbose :
        Whether to log training progress.
    """

    def __init__(
        self,
        max_periods: int = 3,
        max_mask_periods: int = 2,
        candidate_periods: Sequence[float] | None = None,
        mask_candidate_periods: Sequence[float] | None = None,
        kernel_size: int | Sequence[int] = 7,
        boundary: str = "reflect",
        likelihood: str = "gaussian",
        mask_strategy: str = "model",
        gap_fallback: str = "iterative",
        feature_mode: str = "independent",
        detrend_mode: str = "none",
        cross_feature: str = "none",
        n_jobs: int = 1,
        sigma_bounds: tuple[float, float] = (0.1, 5.0),
        max_evals: int = 40,
        n_mask_replicates: int = 2,
        max_fit_samples: int = 256,
        min_prominence_ratio: float = 3.0,
        seed: int = 42,
        device: str | torch.device | list | None = None,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        assert likelihood in SUPPORTED_LIKELIHOODS, f"likelihood must be one of {SUPPORTED_LIKELIHOODS}"
        assert boundary in ("reflect", "nearest"), "boundary must be 'reflect' or 'nearest'"
        assert mask_strategy in ("model", "empirical", "hybrid"), (
            "mask_strategy must be 'model', 'empirical', or 'hybrid'"
        )
        assert gap_fallback in ("iterative", "mean"), "gap_fallback must be 'iterative' or 'mean'"
        assert feature_mode in ("independent", "shared"), "feature_mode must be 'independent' or 'shared'"
        assert detrend_mode in ("auto", "none", "residual"), "detrend_mode must be 'auto', 'none', or 'residual'"
        assert cross_feature in ("auto", "none", "ridge"), "cross_feature must be 'auto', 'none', or 'ridge'"

        super().__init__(
            device=device,
            enable_amp=False,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        self.max_periods = max_periods
        self.max_mask_periods = max_mask_periods
        self.candidate_periods = tuple(candidate_periods) if candidate_periods is not None else None
        self.mask_candidate_periods = tuple(mask_candidate_periods) if mask_candidate_periods is not None else None
        self.kernel_size = kernel_size
        self.boundary = boundary
        self.likelihood = likelihood
        self.mask_strategy = mask_strategy
        self.gap_fallback = gap_fallback
        self.feature_mode = feature_mode
        self.detrend_mode = detrend_mode
        self.cross_feature = cross_feature
        self.n_jobs = n_jobs
        self.sigma_bounds = sigma_bounds
        self.max_evals = max_evals
        self.n_mask_replicates = n_mask_replicates
        self.max_fit_samples = max_fit_samples
        self.min_prominence_ratio = min_prominence_ratio
        self.seed = seed

        self.model = _PMSI(
            max_periods=max_periods,
            max_mask_periods=max_mask_periods,
            candidate_periods=candidate_periods,
            mask_candidate_periods=mask_candidate_periods,
            kernel_size=kernel_size,
            boundary=boundary,
            likelihood=likelihood,
            mask_strategy=mask_strategy,
            gap_fallback=gap_fallback,
            feature_mode=feature_mode,
            detrend_mode=detrend_mode,
            cross_feature=cross_feature,
            n_jobs=n_jobs,
            sigma_bounds=sigma_bounds,
            max_evals=max_evals,
            n_mask_replicates=n_mask_replicates,
            max_fit_samples=max_fit_samples,
            min_prominence_ratio=min_prominence_ratio,
            seed=seed,
        )

    def _apply_checkpoint(self, loaded_file) -> None:
        if isinstance(loaded_file, dict) and isinstance(loaded_file.get("model_state_dict"), dict):
            loaded_dict = loaded_file["model_state_dict"]
            if "cohort_means_buf" in loaded_dict and isinstance(loaded_dict["cohort_means_buf"], torch.Tensor):
                loaded_n_features = int(loaded_dict["cohort_means_buf"].shape[0])
                if self.model.cohort_means_buf.shape[0] != loaded_n_features:
                    self.model._resize_buffers(loaded_n_features)
        super()._apply_checkpoint(loaded_file)
        self.model._sync_from_buffers()

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        X_raw, _ = _load_input_set(train_set, file_type=file_type, include_ori=False)
        X_np = _to_numpy_3d(X_raw)

        val_np = None
        val_ori_np = None
        if val_set is not None:
            v_raw, vo_raw = _load_input_set(val_set, file_type=file_type, include_ori=True)
            if vo_raw is not None:
                val_np = _to_numpy_3d(v_raw)
                val_ori_np = _to_numpy_3d(vo_raw)
            else:
                logger.warning("val_set provided without 'X_ori'; PMSI will tune using synthetic masks on train_set.")

        self.model.fit_arrays(X_np, val_X_3d=val_np, val_X_ori_3d=val_ori_np)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> dict:
        del kwargs
        self.model.eval()
        X_raw, _ = _load_input_set(test_set, file_type=file_type, include_ori=False)
        is_tensor = isinstance(X_raw, torch.Tensor)
        orig_device = X_raw.device if is_tensor else None
        orig_dtype = X_raw.dtype if is_tensor else None

        X_np = _to_numpy_3d(X_raw)
        results = self.model({"X": X_np})
        imputed_np = results["imputed_data"]

        if is_tensor:
            imputed_data = torch.from_numpy(imputed_np).to(device=orig_device, dtype=orig_dtype)
        elif isinstance(X_raw, np.ndarray) and np.issubdtype(X_raw.dtype, np.floating):
            imputed_data = imputed_np.astype(X_raw.dtype, copy=False)
        else:
            imputed_data = imputed_np

        return {"imputation": imputed_data}
