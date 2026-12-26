"""
Core Periodic Multi-Scale Imputation (PMSI) algorithmic engine for PyPOTS.
"""

# Created by Edan Shahmoon and PMSI Contributors
# License: BSD-3-Clause

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from scipy.ndimage import convolve1d
from scipy.optimize import minimize
from scipy.signal import detrend, find_peaks, peak_prominences
from scipy.special import gammaln

_MASK_EPS = 1e-300
_MAX_COMPANIONS = 12
SUPPORTED_LIKELIHOODS = ("gaussian", "bernoulli", "laplace", "poisson", "negative_binomial")


def _discover_periodicities(
    X_2d: np.ndarray,
    *,
    is_mask: bool = False,
    max_periods: int = 3,
    min_period: int = 2,
    min_prominence_ratio: float = 3.0,
    min_period_ratio: float = 1.05,
    integer_snap_tol: float = 0.02,
) -> list[float]:
    """Stage 1/3 periodicity discovery via cohort-averaged DFT magnitude spectrum.

    Follows *Methods — Periodicity discovery* in Ling et al. (*Scientific Reports*, 2026),
    replacing ``astropy`` Lomb-Scargle with linear-detrended real FFT peak selection for
    uniformly sampled grids (observations and binary missingness masks).
    """
    n_samples, n_steps = X_2d.shape
    if max_periods <= 0 or n_samples == 0 or n_steps < 2 * min_period:
        return []

    max_p = n_steps // 2
    spec_sum = np.zeros(n_steps // 2 + 1, dtype=np.float64)
    n_valid = 0

    for i in range(n_samples):
        row = X_2d[i]
        if is_mask:
            series = np.where(np.isnan(row), 0.0, row)
        else:
            obs = ~np.isnan(row)
            if not np.any(obs):
                continue
            series = np.where(obs, row, float(np.mean(row[obs])))

        if np.ptp(series) <= 1e-12:
            continue
        centered = series - float(np.mean(series))
        if not is_mask and n_steps >= 12:
            centered = detrend(centered, type="linear")
        spec_sum += np.abs(np.fft.rfft(centered))
        n_valid += 1

    if n_valid == 0:
        return []

    avg_mag = spec_sum / float(n_valid)
    freqs = np.fft.rfftfreq(n_steps, d=1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        periods_all = np.where(freqs > 0.0, 1.0 / freqs, np.inf)

    valid_idx = np.where((freqs > 0.0) & (periods_all >= float(min_period)) & (periods_all <= float(max_p)))[0]
    if valid_idx.size == 0:
        return []

    valid_mag = avg_mag[valid_idx]
    valid_periods = periods_all[valid_idx]
    bg = max(float(np.median(valid_mag)), 1e-12)

    padded = np.concatenate(([bg], valid_mag, [bg]))
    peaks, _ = find_peaks(padded)
    if peaks.size == 0:
        return []

    prominences = peak_prominences(padded, peaks)[0]
    raw: list[tuple[float, float]] = []
    for pos, prom in zip(peaks, prominences, strict=True):
        idx = int(pos) - 1
        mag = float(valid_mag[idx])
        snr = mag / bg
        if prom <= 0.0:
            continue
        if snr < min_prominence_ratio and (prom / bg + 1.0) < min_prominence_ratio:
            continue
        period = float(valid_periods[idx])
        rounded = round(period)
        if rounded >= min_period and abs(period - rounded) / period <= integer_snap_tol:
            period = float(int(rounded))
        raw.append((mag, period))

    raw.sort(key=lambda item: item[0], reverse=True)
    selected: list[float] = []
    for _, period in raw:
        if any(max(period, prev) / min(period, prev) < min_period_ratio for prev in selected):
            continue
        selected.append(period)
        if len(selected) >= max_periods:
            break
    return selected


def _validate_periods(periods: Sequence[float] | None, n_steps: int, min_period: int = 2) -> list[float]:
    if not periods:
        return []
    max_p = n_steps // 2
    valid: list[float] = []
    for raw_p in periods:
        p = float(raw_p)
        if not np.isfinite(p) or p < float(min_period) or p > float(max_p):
            continue
        rounded = round(p)
        if abs(p - rounded) <= 1e-6:
            p = float(int(rounded))
        if not any(abs(p - prev) <= 1e-6 for prev in valid):
            valid.append(p)
    return valid


def _can_fold_exact(periods: Sequence[float]) -> bool:
    if len(periods) == 0:
        return True
    ints: list[int] = []
    for p in periods:
        r = round(float(p))
        if abs(float(p) - r) > 1e-6 or r < 2:
            return False
        ints.append(int(r))
    sorted_p = sorted(ints)
    if len(set(sorted_p)) != len(sorted_p):
        return False
    return all(sorted_p[i] % sorted_p[i - 1] == 0 for i in range(1, len(sorted_p)))


def _resolve_kernel_sizes(
    n_dims: int,
    kernel_size: int | Sequence[int],
    axis_lengths: Sequence[int] | None = None,
) -> tuple[int, ...]:
    if isinstance(kernel_size, (int, np.integer)):
        raw = [int(kernel_size)] * n_dims
    else:
        raw = [int(s) for s in kernel_size]
        if len(raw) < n_dims:
            raw = raw + [raw[-1] if raw else 7] * (n_dims - len(raw))
        elif len(raw) > n_dims:
            raw = raw[:n_dims]

    resolved: list[int] = []
    for idx, s in enumerate(raw):
        odd_s = max(1, s)
        if odd_s % 2 == 0:
            odd_s += 1
        if axis_lengths is not None:
            max_odd = max(1, 2 * max(1, int(axis_lengths[idx])) - 1)
            odd_s = min(odd_s, max_odd)
        resolved.append(odd_s)
    return tuple(resolved)


def _make_1d_gaussian(size: int, stddev: float) -> np.ndarray:
    k_size = max(1, int(size))
    if k_size % 2 == 0:
        k_size += 1
    if k_size == 1:
        return np.array([1.0], dtype=np.float64)
    sigma = max(float(stddev), 1e-5)
    grid = np.arange(k_size, dtype=np.float64) - (k_size // 2)
    k = np.exp(-0.5 * (grid / sigma) ** 2)
    return k / np.sum(k)


def _boundary_indices(indices: np.ndarray, length: int, boundary: str) -> np.ndarray:
    if length <= 1:
        return np.zeros_like(indices, dtype=np.int64)
    if boundary == "nearest":
        return np.clip(indices, 0, length - 1)
    period = 2 * length
    mod = np.mod(indices, period)
    return np.where(mod >= length, period - 1 - mod, mod)


def _estimate_local_baseline(
    X_2d: np.ndarray,
    period: float,
    fallback_fill_value: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(X_2d, dtype=np.float64)
    n_samples, n_steps = arr.shape
    obs_mask = ~np.isnan(arr)

    filled = arr.copy()
    if np.isnan(filled).any():
        x_grid = np.arange(n_steps, dtype=np.float64)
        for i in range(n_samples):
            nans = np.isnan(filled[i])
            obs_i = ~nans
            if np.any(nans) and np.any(obs_i):
                filled[i, nans] = np.interp(x_grid[nans], x_grid[obs_i], filled[i, obs_i])

    if np.isnan(filled).any():
        safe_cohort = float(fallback_fill_value) if np.isfinite(fallback_fill_value) else 0.0
        for i in range(n_samples):
            nan_row = np.isnan(filled[i])
            if np.any(nan_row):
                fill_v = float(np.mean(arr[i, obs_mask[i]])) if np.any(obs_mask[i]) else safe_cohort
                filled[i, nan_row] = fill_v

    p_int = max(2, round(float(period)))
    sigma_trend = max(1.5, 0.5 * float(p_int))
    win = min(max(5, (2 * p_int) | 1), max(5, 2 * n_steps - 1))
    if win % 2 == 0:
        win = max(3, win - 1)

    if n_steps > 1 and win > 1:
        k1d = _make_1d_gaussian(win, sigma_trend)
        return convolve1d(filled, k1d, axis=1, mode="reflect")
    return filled


def _convolve_batch(
    X_2d: np.ndarray,
    periods: Sequence[float],
    stddevs: Sequence[float],
    kernel_size: int | Sequence[int] = 7,
    *,
    boundary: str = "reflect",
    preserve_observed: bool = True,
    gap_fallback: str = "iterative",
    max_fallback_iters: int = 5,
    fallback_fill_value: float = 0.0,
    detrend_period: float | None = None,
) -> np.ndarray:
    arr = np.asarray(X_2d, dtype=np.float64).copy()
    n_samples, orig_len = arr.shape
    k_sizes = _resolve_kernel_sizes(1 + len(periods), kernel_size)
    use_exact = _can_fold_exact(periods)
    obs_mask = ~np.isnan(arr)

    baseline: np.ndarray | None = None
    work_arr = arr
    eff_fallback = fallback_fill_value
    if detrend_period is not None and len(periods) >= 1:
        baseline = _estimate_local_baseline(arr, detrend_period, fallback_fill_value=fallback_fill_value)
        work_arr = np.where(obs_mask, arr - baseline, np.nan)
        eff_fallback = 0.0

    def _single_pass(cur: np.ndarray, cur_stddevs: Sequence[float]) -> np.ndarray:
        if use_exact:
            if len(periods) == 0:
                folded = cur
                axis_shape = (orig_len,)
                perm: tuple[int, ...] = ()
            else:
                ints = [round(float(p)) for p in periods]
                perm = tuple(sorted(range(len(ints)), key=lambda idx: ints[idx]))
                sorted_p = [ints[idx] for idx in perm]
                max_p = sorted_p[-1]
                n_outer = math.ceil(orig_len / max_p)
                padded_len = n_outer * max_p
                if padded_len > orig_len:
                    pad_block = np.full((n_samples, padded_len - orig_len), np.nan, dtype=np.float64)
                    padded = np.concatenate((cur, pad_block), axis=1)
                else:
                    padded = cur
                factors = [n_outer] + [sorted_p[i] // sorted_p[i - 1] for i in range(len(sorted_p) - 1, 0, -1)]
                factors.append(sorted_p[0])
                axis_shape = tuple(factors)
                folded = padded.reshape((n_samples, *axis_shape))

            sorted_stddevs = [float(cur_stddevs[0])] + [float(cur_stddevs[1 + i]) for i in perm]
            sorted_ksizes = [int(k_sizes[0])] + [int(k_sizes[1 + i]) for i in perm]
            ax_stds = list(reversed(sorted_stddevs))
            ax_ksz = _resolve_kernel_sizes(1 + len(periods), list(reversed(sorted_ksizes)), axis_lengths=axis_shape)
            scipy_mode = "nearest" if boundary == "nearest" else "reflect"

            vals = np.where(np.isnan(folded), 0.0, folded)
            mask = (~np.isnan(folded)).astype(np.float64)
            for s_idx, (ax_len, k_sz, sig) in enumerate(zip(axis_shape, ax_ksz, ax_stds, strict=True)):
                if ax_len <= 1 or k_sz <= 1:
                    continue
                k1d = _make_1d_gaussian(k_sz, sig)
                vals = convolve1d(vals, k1d, axis=s_idx + 1, mode=scipy_mode)
                mask = convolve1d(mask, k1d, axis=s_idx + 1, mode=scipy_mode)
            with np.errstate(divide="ignore", invalid="ignore"):
                imp_folded = np.where(mask > _MASK_EPS, vals / mask, np.nan)
            return imp_folded.reshape(n_samples, -1)[:, :orig_len].copy()

        # General lattice path for non-nested / fractional periods
        scales = (1.0, *[float(p) for p in periods])
        ax_offs = [np.arange(-(sz // 2), sz // 2 + 1, dtype=np.float64) for sz in k_sizes]
        ax_w = []
        for offs, sig in zip(ax_offs, cur_stddevs, strict=True):
            w = np.exp(-0.5 * (offs / max(float(sig), 1e-5)) ** 2)
            ax_w.append(w / np.sum(w))

        tot_offs = ax_offs[0] * scales[0]
        tot_w = ax_w[0]
        for sc, offs, w in zip(scales[1:], ax_offs[1:], ax_w[1:], strict=True):
            tot_offs = (tot_offs[:, None] + offs[None, :] * sc).ravel()
            tot_w = (tot_w[:, None] * w[None, :]).ravel()
        uniq_offs, inv = np.unique(np.rint(tot_offs).astype(np.int64), return_inverse=True)
        agg_w = np.zeros(uniq_offs.shape[0], dtype=np.float64)
        np.add.at(agg_w, inv, tot_w)
        agg_w /= np.sum(agg_w)

        vals = np.where(np.isnan(cur), 0.0, cur)
        mask = (~np.isnan(cur)).astype(np.float64)
        base_idx = np.arange(orig_len, dtype=np.int64)
        num = np.zeros((n_samples, orig_len), dtype=np.float64)
        den = np.zeros((n_samples, orig_len), dtype=np.float64)
        w_thresh = 1e-4 * float(np.max(agg_w)) if agg_w.size > 0 else 0.0
        for off, w in zip(uniq_offs, agg_w, strict=True):
            if w <= 0.0 or w < w_thresh:
                continue
            idx = _boundary_indices(base_idx + int(off), orig_len, boundary)
            num += w * vals[:, idx]
            den += w * mask[:, idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > _MASK_EPS, num / den, np.nan)

    pred = _single_pass(work_arr, stddevs)
    out = np.where(obs_mask, work_arr, pred) if preserve_observed else pred

    if gap_fallback == "iterative" and np.isnan(out).any():
        cur_sig = np.asarray(stddevs, dtype=np.float64)
        for it in range(max_fallback_iters):
            if it >= 1:
                cur_sig = np.minimum(cur_sig * 1.5, 20.0)
            pred_it = _single_pass(out, cur_sig)
            out = np.where(obs_mask, work_arr, pred_it) if preserve_observed else pred_it
            if not np.isnan(out).any():
                break
        if np.isnan(out).any():
            x_grid = np.arange(orig_len, dtype=np.float64)
            for i in range(n_samples):
                nans = np.isnan(out[i])
                obs_i = ~nans
                if np.any(nans) and np.any(obs_i):
                    out[i, nans] = np.interp(x_grid[nans], x_grid[obs_i], out[i, obs_i])
            if preserve_observed:
                out = np.where(obs_mask, work_arr, out)

    if np.isnan(out).any():
        safe_cohort = float(eff_fallback) if np.isfinite(eff_fallback) else 0.0
        for i in range(n_samples):
            nan_row = np.isnan(out[i])
            if np.any(nan_row):
                fill_v = float(np.mean(work_arr[i, obs_mask[i]])) if np.any(obs_mask[i]) else safe_cohort
                out[i, nan_row] = fill_v

    if baseline is not None:
        out = baseline + out
        if preserve_observed:
            out = np.where(obs_mask, arr, out)

    return out


def _compute_aic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
    n_params: int,
    likelihood: str,
    eps: float = 1e-12,
) -> float:
    """Compute penalized AIC on held-out entries ``eval_mask``.

    Implements Paper Eq. (1) for ``bernoulli`` (missingness mechanism) and Eq. (4) for
    ``gaussian`` (observation imputation) in Ling et al. (*Scientific Reports*, 2026),
    plus modular extensions for ``laplace``, ``poisson``, and ``negative_binomial``.
    """
    mask = np.asarray(eval_mask, dtype=bool) & ~np.isnan(y_true) & ~np.isnan(y_pred)
    if not np.any(mask):
        return float("inf")
    k_pen = 2.0 * float(n_params)

    if likelihood == "gaussian":
        total = 0.0
        for i in range(y_true.shape[0]):
            m_i = mask[i]
            n_i = int(np.sum(m_i))
            if n_i == 0:
                continue
            res = y_pred[i, m_i] - y_true[i, m_i]
            total += float(n_i) * np.log(max(float(np.sum(res * res)), eps) / float(n_i))
        return float(k_pen + total)

    if likelihood == "bernoulli":
        y_v = np.clip(y_true[mask], 0.0, 1.0)
        p_v = np.clip(y_pred[mask], 1e-6, 1.0 - 1e-6)
        return float(k_pen - 2.0 * np.sum(y_v * np.log(p_v) + (1.0 - y_v) * np.log(1.0 - p_v)))

    if likelihood == "laplace":
        total = 0.0
        for i in range(y_true.shape[0]):
            m_i = mask[i]
            n_i = int(np.sum(m_i))
            if n_i == 0:
                continue
            mae_i = max(float(np.mean(np.abs(y_pred[i, m_i] - y_true[i, m_i]))), eps)
            total += 2.0 * float(n_i) * (1.0 + np.log(2.0 * mae_i))
        return float(k_pen + total)

    if likelihood == "poisson":
        y_v = np.clip(y_true[mask], 0.0, None)
        lam = np.clip(y_pred[mask], 1e-6, None)
        return float(k_pen - 2.0 * np.sum(y_v * np.log(lam) - lam - gammaln(y_v + 1.0)))

    y_v = np.clip(y_true[mask], 0.0, None)
    mu = np.clip(y_pred[mask], 1e-6, None)
    alpha = max(float(np.mean((y_v - mu) ** 2 - mu)) / max(float(np.mean(mu * mu)), 1e-6), 1e-4)
    r = 1.0 / alpha
    ll = float(
        np.sum(
            gammaln(y_v + r) - gammaln(r) - gammaln(y_v + 1.0) + r * np.log(r / (r + mu)) + y_v * np.log(mu / (r + mu))
        )
    )
    return float(k_pen - 2.0 * ll)


def _optimize_stddevs(
    obj_fn: Callable[[np.ndarray], float],
    n_dims: int,
    sigma_bounds: tuple[float, float],
    max_evals: int,
    seed: int,
) -> tuple[tuple[float, ...], float]:
    lo, hi = float(sigma_bounds[0]), float(sigma_bounds[1])
    budget = max(5, int(max_evals))
    rng = np.random.default_rng(seed)
    best_x = np.full(n_dims, 1.0, dtype=np.float64)
    best_loss = float("inf")
    eval_count = 0

    def tracked(x: np.ndarray) -> float:
        nonlocal best_x, best_loss, eval_count
        clipped = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
        val = float(obj_fn(clipped))
        if not np.isfinite(val):
            val = 1e30
        eval_count += 1
        if val < best_loss:
            best_loss = val
            best_x = clipped.copy()
        return val

    anchors = [
        np.full(n_dims, np.clip(0.25, lo, hi)),
        np.full(n_dims, np.clip(0.75, lo, hi)),
        np.full(n_dims, np.clip(1.5, lo, hi)),
        np.full(n_dims, np.clip(3.0, lo, hi)),
    ]
    n_init = min(max(6, 4 * n_dims), max(4, budget // 2))
    inits = list(anchors[:n_init])
    while len(inits) < n_init:
        inits.append(np.exp(rng.uniform(np.log(lo), np.log(hi), size=n_dims)))

    scored = []
    for pt in inits:
        if eval_count >= budget:
            break
        scored.append((tracked(pt), pt))
    scored.sort(key=lambda item: item[0])

    remaining = budget - eval_count
    if remaining >= 4 and scored:
        starts = [scored[0][1]]
        for _, pt in scored[1:]:
            if np.linalg.norm(pt - starts[0]) > 0.25:
                starts.append(pt)
                break
        per_start = max(4, remaining // len(starts))
        for start in starts:
            if eval_count >= budget:
                break
            max_local = min(per_start, budget - eval_count)
            if max_local < 3:
                break
            minimize(
                tracked,
                start,
                method="Powell",
                bounds=[(lo, hi)] * n_dims,
                options={"maxfev": max_local, "xtol": 2e-2, "ftol": 1e-3},
            )

    return tuple(float(v) for v in best_x), float(best_loss)


def _two_layer_aic(
    eval_fn: Callable[[tuple[float, ...], np.ndarray], float],
    candidate_periods: Sequence[float],
    sigma_bounds: tuple[float, float],
    max_evals: int,
    seed: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    best_periods: tuple[float, ...] = ()
    best_stddevs, best_aic = _optimize_stddevs(
        lambda s: eval_fn((), s),
        n_dims=1,
        sigma_bounds=sigma_bounds,
        max_evals=max_evals,
        seed=seed,
    )
    remaining = [float(p) for p in candidate_periods]
    chosen: list[float] = []
    eval_idx = 1

    while remaining:
        step_best_p: tuple[float, ...] | None = None
        step_best_s: tuple[float, ...] | None = None
        step_best_aic = float("inf")
        step_cand: float | None = None
        for cand_p in remaining:
            trial = (*chosen, cand_p)
            stddevs, aic = _optimize_stddevs(
                lambda s, p=trial: eval_fn(p, s),
                n_dims=1 + len(trial),
                sigma_bounds=sigma_bounds,
                max_evals=max_evals,
                seed=seed + 101 * eval_idx,
            )
            eval_idx += 1
            if aic < step_best_aic - 1e-9:
                step_best_aic = aic
                step_best_p = trial
                step_best_s = stddevs
                step_cand = cand_p
        if step_best_p is not None and step_best_aic < best_aic - 1e-9:
            best_aic = step_best_aic
            best_periods = step_best_p
            assert step_best_s is not None and step_cand is not None
            best_stddevs = step_best_s
            chosen.append(step_cand)
            remaining.remove(step_cand)
        else:
            break

    return best_periods, best_stddevs


def _calibrate_probs(probs: np.ndarray, target_mean: float) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    if abs(float(np.mean(clipped)) - target_mean) < 1e-3:
        return clipped
    logits = np.log(clipped / (1.0 - clipped))
    lo, hi = -12.0, 12.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if float(np.mean(1.0 / (1.0 + np.exp(-(logits + mid))))) < target_mean:
            lo = mid
        else:
            hi = mid
    return np.clip(1.0 / (1.0 + np.exp(-(logits + 0.5 * (lo + hi)))), 1e-6, 1.0 - 1e-6)


_RIDGE_ALPHAS = (1.0, 10.0, 50.0, 200.0, 1000.0)


def _build_companion_features(
    X_masked_3d: np.ndarray,
    X_temp_3d: np.ndarray,
    X_smooth_3d: np.ndarray,
    companion_indices: Sequence[int],
    companion_means: Sequence[float],
    companion_stds: Sequence[float],
) -> np.ndarray:
    n_samples, n_steps, _ = X_masked_3d.shape
    Z = np.zeros((n_samples, n_steps, 2 * len(companion_indices)), dtype=np.float64)
    for k, (c_idx, mu_c, sd_c) in enumerate(zip(companion_indices, companion_means, companion_stds, strict=True)):
        inv_sd = 1.0 / max(float(sd_c), 1e-6)
        raw_c = X_masked_3d[:, :, c_idx]
        obs_c = ~np.isnan(raw_c)
        filled_c = np.where(obs_c, raw_c, X_temp_3d[:, :, c_idx])
        Z[:, :, 2 * k] = (filled_c - float(mu_c)) * inv_sd
        Z[:, :, 2 * k + 1] = np.where(obs_c, (filled_c - X_smooth_3d[:, :, c_idx]) * inv_sd, 0.0)
    return Z


def _fit_ridge_closed_form(Z_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, float, float]:
    z_mean = np.mean(Z_tr, axis=0)
    y_mean = float(np.mean(y_tr))
    Zc = Z_tr - z_mean
    yc = y_tr - y_mean
    _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    s2 = s * s
    denom = s2 + float(alpha)
    eff_df = float(np.sum(s2 / denom))
    w = vt.T @ ((vt @ (Zc.T @ yc)) / denom)
    return w, y_mean - float(z_mean @ w), eff_df


def _select_top_companions(X_3d: np.ndarray, target_idx: int, max_companions: int = 12) -> tuple[int, ...]:
    n_features = X_3d.shape[2]
    y_flat = X_3d[:, :, target_idx].ravel()
    obs_y = ~np.isnan(y_flat)
    scored: list[tuple[float, int]] = []
    for c in range(n_features):
        if c == target_idx:
            continue
        x_flat = X_3d[:, :, c].ravel()
        joint = obs_y & (~np.isnan(x_flat))
        if int(np.sum(joint)) < 10:
            scored.append((0.0, c))
            continue
        yc = y_flat[joint] - float(np.mean(y_flat[joint]))
        xc = x_flat[joint] - float(np.mean(x_flat[joint]))
        denom = float(np.sqrt(np.sum(yc * yc) * np.sum(xc * xc)))
        corr = abs(float(np.sum(yc * xc)) / denom) if denom > 1e-12 else 0.0
        scored.append((corr, c))
    scored.sort(key=lambda item: item[0], reverse=True)
    return tuple(c for _, c in scored[:max_companions])


class _PMSI(torch.nn.Module):
    """PyPOTS-compatible tensor-buffer state container and PMSI algorithmic core.

    Implements the four-stage PMSI framework from Ling, Shahmoon, Brandeau, & Yamin
    (*Scientific Reports*, 2026; DOI: ``10.1038/s41598-026-71659-z``):

    1. Periodicity discovery (*Methods — Periodicity discovery*).
    2. Separable multi-scale masked Gaussian convolution over folded periodic tensors
       (*Methods — Multi-scale periodic kernel imputation*).
    3. Bernoulli-AIC missingness mechanism modeling (*Methods — Eq. (1)*) and synthetic
       mask sampling.
    4. Greedy forward two-layer AIC minimization across bandwidths and periodic
       dimensions (*Methods — Eq. (4)* for Gaussian observations).

    Fitted state is stored purely in registered ``torch.Tensor`` buffers so PyPOTS
    ``safetensors`` checkpoints work without ``get_extra_state`` or pickle fallback.
    Optional ``detrend_mode`` and ``cross_feature`` extensions default to ``"none"``
    for faithful paper comparisons.
    """

    def __init__(
        self,
        *,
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
    ) -> None:
        super().__init__()
        self.max_periods = int(max_periods)
        self.max_mask_periods = int(max_mask_periods)
        self.candidate_periods = [float(p) for p in candidate_periods] if candidate_periods is not None else None
        self.mask_candidate_periods = (
            [float(p) for p in mask_candidate_periods] if mask_candidate_periods is not None else None
        )
        self.kernel_size = kernel_size
        self.boundary = boundary
        self.likelihood = likelihood
        self.mask_strategy = mask_strategy
        self.gap_fallback = gap_fallback
        self.feature_mode = feature_mode
        self.detrend_mode = detrend_mode
        self.cross_feature = cross_feature
        self.n_jobs = int(n_jobs)
        self.sigma_bounds = (float(sigma_bounds[0]), float(sigma_bounds[1]))
        self.max_evals = int(max_evals)
        self.n_mask_replicates = max(1, int(n_mask_replicates))
        self.max_fit_samples = max(1, int(max_fit_samples))
        self.min_prominence_ratio = float(min_prominence_ratio)
        self.seed = int(seed)

        self.is_fitted_: bool = False
        self.n_features_: int | None = None
        self.feature_params_: list[dict[str, Any]] = []

        # Tensor-only registered buffers for safetensors checkpoint compatibility
        self._register_state_buffers(0)

    def _register_state_buffers(self, n_features: int) -> None:
        n_f = max(0, int(n_features))
        max_p = max(1, self.max_periods)
        self.register_buffer("is_fitted_buf", torch.zeros((), dtype=torch.bool))
        self.register_buffer("n_features_buf", torch.tensor(n_f, dtype=torch.int64))
        self.register_buffer("cohort_means_buf", torch.zeros(n_f, dtype=torch.float64))
        self.register_buffer("n_periods_buf", torch.zeros(n_f, dtype=torch.int64))
        self.register_buffer("selected_periods_buf", torch.zeros((n_f, max_p), dtype=torch.float64))
        self.register_buffer("stddevs_buf", torch.ones((n_f, max_p + 1), dtype=torch.float64))
        self.register_buffer("detrend_periods_buf", torch.full((n_f,), float("nan"), dtype=torch.float64))
        self.register_buffer("cf_enabled_buf", torch.zeros(n_f, dtype=torch.bool))
        self.register_buffer("cf_n_companions_buf", torch.zeros(n_f, dtype=torch.int64))
        self.register_buffer("cf_companions_buf", torch.zeros((n_f, _MAX_COMPANIONS), dtype=torch.int64))
        self.register_buffer("cf_means_buf", torch.zeros((n_f, _MAX_COMPANIONS), dtype=torch.float64))
        self.register_buffer("cf_stds_buf", torch.ones((n_f, _MAX_COMPANIONS), dtype=torch.float64))
        self.register_buffer("cf_weights_buf", torch.zeros((n_f, 2 * _MAX_COMPANIONS), dtype=torch.float64))
        self.register_buffer("cf_intercepts_buf", torch.zeros(n_f, dtype=torch.float64))

    def _resize_buffers(self, n_features: int) -> None:
        self._register_state_buffers(n_features)

    def _sync_to_buffers(self) -> None:
        n_f = int(self.n_features_ or 0)
        self._resize_buffers(n_f)
        self.is_fitted_buf.fill_(bool(self.is_fitted_))
        self.n_features_buf.fill_(n_f)

        max_p = max(1, self.max_periods)
        for f_idx, params in enumerate(self.feature_params_):
            self.cohort_means_buf[f_idx] = float(params["cohort_mean"])
            periods = tuple(float(p) for p in params["periods"])[:max_p]
            n_p = len(periods)
            self.n_periods_buf[f_idx] = n_p
            if n_p > 0:
                self.selected_periods_buf[f_idx, :n_p] = torch.tensor(periods, dtype=torch.float64)
            stddevs = tuple(float(s) for s in params["stddevs"])[: max_p + 1]
            self.stddevs_buf[f_idx, : len(stddevs)] = torch.tensor(stddevs, dtype=torch.float64)
            det_p = params.get("detrend_period")
            self.detrend_periods_buf[f_idx] = float(det_p) if det_p is not None else float("nan")

            cf = params.get("cross_feature")
            if cf and cf.get("enabled"):
                comps = tuple(int(c) for c in cf["companion_indices"])[:_MAX_COMPANIONS]
                n_c = len(comps)
                self.cf_enabled_buf[f_idx] = True
                self.cf_n_companions_buf[f_idx] = n_c
                if n_c > 0:
                    self.cf_companions_buf[f_idx, :n_c] = torch.tensor(comps, dtype=torch.int64)
                    self.cf_means_buf[f_idx, :n_c] = torch.tensor(
                        [float(v) for v in cf["companion_means"][:n_c]], dtype=torch.float64
                    )
                    self.cf_stds_buf[f_idx, :n_c] = torch.tensor(
                        [float(v) for v in cf["companion_stds"][:n_c]], dtype=torch.float64
                    )
                    w_vals = [float(v) for v in cf["weights"][: 2 * n_c]]
                    self.cf_weights_buf[f_idx, : len(w_vals)] = torch.tensor(w_vals, dtype=torch.float64)
                self.cf_intercepts_buf[f_idx] = float(cf["intercept"])

    def _sync_from_buffers(self) -> None:
        self.is_fitted_ = bool(self.is_fitted_buf.item())
        n_f = int(self.n_features_buf.item())
        self.n_features_ = n_f if self.is_fitted_ else None
        params_list: list[dict[str, Any]] = []
        if self.is_fitted_:
            for f_idx in range(n_f):
                n_p = int(self.n_periods_buf[f_idx].item())
                periods = tuple(float(v) for v in self.selected_periods_buf[f_idx, :n_p].tolist())
                stddevs = tuple(float(v) for v in self.stddevs_buf[f_idx, : n_p + 1].tolist())
                det_val = float(self.detrend_periods_buf[f_idx].item())
                entry: dict[str, Any] = {
                    "periods": periods,
                    "stddevs": stddevs,
                    "cohort_mean": float(self.cohort_means_buf[f_idx].item()),
                    "detrend_period": det_val if math.isfinite(det_val) else None,
                }
                if bool(self.cf_enabled_buf[f_idx].item()):
                    n_c = int(self.cf_n_companions_buf[f_idx].item())
                    entry["cross_feature"] = {
                        "enabled": True,
                        "companion_indices": tuple(int(v) for v in self.cf_companions_buf[f_idx, :n_c].tolist()),
                        "companion_means": tuple(float(v) for v in self.cf_means_buf[f_idx, :n_c].tolist()),
                        "companion_stds": tuple(float(v) for v in self.cf_stds_buf[f_idx, :n_c].tolist()),
                        "weights": tuple(float(v) for v in self.cf_weights_buf[f_idx, : 2 * n_c].tolist()),
                        "intercept": float(self.cf_intercepts_buf[f_idx].item()),
                    }
                params_list.append(entry)
        self.feature_params_ = params_list

    def fit_arrays(
        self,
        X_3d: np.ndarray,
        val_X_3d: np.ndarray | None = None,
        val_X_ori_3d: np.ndarray | None = None,
    ) -> None:
        n_samples, n_steps, n_features = X_3d.shape
        self.n_features_ = n_features
        self.feature_params_ = []

        if self.feature_mode == "shared" and n_features > 1:
            pooled = X_3d.transpose(0, 2, 1).reshape(n_samples * n_features, n_steps)
            vp = val_X_3d.transpose(0, 2, 1).reshape(-1, n_steps) if val_X_3d is not None else None
            vop = val_X_ori_3d.transpose(0, 2, 1).reshape(-1, n_steps) if val_X_ori_3d is not None else None
            shared = self._fit_2d(pooled, vp, vop, self.seed)
            for f_idx in range(n_features):
                obs_f = ~np.isnan(X_3d[:, :, f_idx])
                c_mean = float(np.mean(X_3d[:, :, f_idx][obs_f])) if np.any(obs_f) else shared["cohort_mean"]
                entry = dict(shared)
                entry["cohort_mean"] = c_mean
                self.feature_params_.append(entry)
        else:
            workers = (os.cpu_count() or 1) if self.n_jobs < 0 else max(1, self.n_jobs)
            workers = min(workers, n_features)
            if workers > 1 and n_features > 1:

                def _fit_idx(f_idx: int) -> dict[str, Any]:
                    v_f = val_X_3d[:, :, f_idx] if val_X_3d is not None else None
                    vo_f = val_X_ori_3d[:, :, f_idx] if val_X_ori_3d is not None else None
                    return self._fit_2d(X_3d[:, :, f_idx], v_f, vo_f, self.seed + 37 * f_idx)

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    self.feature_params_ = list(pool.map(_fit_idx, range(n_features)))
            else:
                for f_idx in range(n_features):
                    v_f = val_X_3d[:, :, f_idx] if val_X_3d is not None else None
                    vo_f = val_X_ori_3d[:, :, f_idx] if val_X_ori_3d is not None else None
                    self.feature_params_.append(self._fit_2d(X_3d[:, :, f_idx], v_f, vo_f, self.seed + 37 * f_idx))

        if n_features > 1 and self.cross_feature != "none":
            self._fit_cross_feature(X_3d, val_X_3d, val_X_ori_3d)

        self.is_fitted_ = True
        self._sync_to_buffers()

    def _fit_2d(
        self,
        X_2d: np.ndarray,
        val_2d: np.ndarray | None,
        val_ori_2d: np.ndarray | None,
        seed: int,
    ) -> dict[str, Any]:
        n_samples, n_steps = X_2d.shape
        obs_mask = ~np.isnan(X_2d)
        cohort_mean = float(np.mean(X_2d[obs_mask])) if np.any(obs_mask) else 0.0

        # Stage 3: Missingness mechanism fit & synthetic mask sampling
        M_2d = ~obs_mask
        emp_rate = float(np.mean(M_2d))
        rng = np.random.default_rng(seed)

        miss_fitted = False
        miss_periods: tuple[float, ...] = ()
        miss_stddevs: tuple[float, ...] = (1.0,)
        if 1e-4 <= emp_rate <= 1.0 - 1e-4 and n_steps >= 4 and n_samples > 0:
            idx_m = rng.choice(n_samples, size=min(n_samples, self.max_fit_samples), replace=False)
            M_sub = M_2d[idx_m]
            m_cands = (
                _validate_periods(self.mask_candidate_periods, n_steps)
                if self.mask_candidate_periods is not None
                else _discover_periodicities(
                    M_sub.astype(np.float64),
                    is_mask=True,
                    max_periods=self.max_mask_periods,
                    min_prominence_ratio=self.min_prominence_ratio,
                )
            )
            eval_m = rng.random(M_sub.shape) < 0.2
            if not np.any(M_sub & eval_m) and np.any(M_sub):
                coords = np.argwhere(M_sub)
                pick = coords[rng.integers(0, len(coords))]
                eval_m[pick[0], pick[1]] = True
            if not np.any((~M_sub) & eval_m) and np.any(~M_sub):
                coords = np.argwhere(~M_sub)
                pick = coords[rng.integers(0, len(coords))]
                eval_m[pick[0], pick[1]] = True

            M_float = M_sub.astype(np.float64)
            M_masked = M_float.copy()
            M_masked[eval_m] = np.nan

            def miss_obj(periods: tuple[float, ...], stddevs: np.ndarray) -> float:
                p_hat = _convolve_batch(
                    M_masked,
                    periods,
                    stddevs,
                    kernel_size=self.kernel_size,
                    boundary=self.boundary,
                    preserve_observed=False,
                    gap_fallback="mean",
                    fallback_fill_value=emp_rate,
                )
                return _compute_aic(M_float, p_hat, eval_m, 1 + len(periods), "bernoulli")

            miss_periods, miss_stddevs = _two_layer_aic(
                miss_obj, m_cands, self.sigma_bounds, min(25, self.max_evals), seed
            )
            miss_fitted = True

        if np.sum(obs_mask) < 2 or n_steps < 2:
            return {"periods": (), "stddevs": (1.0,), "cohort_mean": cohort_mean, "detrend_period": None}

        obs_cands = (
            _validate_periods(self.candidate_periods, n_steps)
            if self.candidate_periods is not None
            else _discover_periodicities(
                X_2d,
                is_mask=False,
                max_periods=self.max_periods,
                min_prominence_ratio=self.min_prominence_ratio,
            )
        )

        eval_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if val_2d is not None and val_ori_2d is not None:
            val_ind = np.isnan(val_2d) & (~np.isnan(val_ori_2d))
            if np.any(val_ind):
                if val_2d.shape[0] > self.max_fit_samples:
                    idx_v = rng.choice(val_2d.shape[0], size=self.max_fit_samples, replace=False)
                    eval_batches.append((val_2d[idx_v], val_ori_2d[idx_v], val_ind[idx_v]))
                else:
                    eval_batches.append((val_2d, val_ori_2d, val_ind))

        if not eval_batches:
            eligible = np.where(np.sum(obs_mask, axis=1) >= 2)[0]
            if eligible.size == 0:
                return {"periods": (), "stddevs": (1.0,), "cohort_mean": cohort_mean, "detrend_period": None}
            chosen = (
                rng.choice(eligible, size=self.max_fit_samples, replace=False)
                if eligible.size > self.max_fit_samples
                else eligible
            )
            X_sub = X_2d[chosen]
            obs_sub = ~np.isnan(X_sub)
            target_rate = float(np.clip(max(emp_rate if miss_fitted else 0.1, 0.08), 0.05, 0.30))

            p_field = None
            if miss_fitted and self.mask_strategy in ("model", "hybrid"):
                m_sub = np.isnan(X_sub).astype(np.float64)
                p_field = _convolve_batch(
                    m_sub,
                    miss_periods,
                    miss_stddevs,
                    kernel_size=self.kernel_size,
                    boundary=self.boundary,
                    preserve_observed=False,
                    gap_fallback="mean",
                    fallback_fill_value=emp_rate,
                )
                p_field = _calibrate_probs(p_field, target_rate)

            pool = M_2d[np.any(M_2d, axis=1)]
            for rep in range(self.n_mask_replicates):
                if (self.mask_strategy == "empirical" and pool.shape[0] > 0) or (
                    self.mask_strategy == "hybrid" and rep % 2 == 1 and pool.shape[0] > 0
                ):
                    raw = pool[rng.integers(0, pool.shape[0], size=X_sub.shape[0])]
                elif p_field is not None:
                    raw = rng.random(X_sub.shape) < p_field
                else:
                    raw = rng.random(X_sub.shape) < (0.5 * target_rate)
                    if n_steps >= 6:
                        blk = min(max(2, n_steps // 12), 12)
                        for i in range(X_sub.shape[0]):
                            if rng.random() < 0.7:
                                st = int(rng.integers(0, max(1, n_steps - blk + 1)))
                                raw[i, st : st + blk] = True

                syn = raw & obs_sub
                for i in range(X_sub.shape[0]):
                    o_idx = np.where(obs_sub[i])[0]
                    if o_idx.size < 2:
                        syn[i, :] = False
                        continue
                    if np.all(syn[i, o_idx]):
                        syn[i, o_idx[rng.integers(0, o_idx.size)]] = False
                    elif not np.any(syn[i, o_idx]):
                        syn[i, o_idx[rng.integers(0, o_idx.size)]] = True
                if np.any(syn):
                    X_m = X_sub.copy()
                    X_m[syn] = np.nan
                    eval_batches.append((X_m, X_sub, syn))

        if not eval_batches:
            return {"periods": (), "stddevs": (1.0,), "cohort_mean": cohort_mean, "detrend_period": None}

        def _make_obs_obj(detrend_p: float | None):
            extra_p = 1 if detrend_p is not None else 0

            def obs_obj(periods: tuple[float, ...], stddevs: np.ndarray) -> float:
                eff_det = detrend_p if len(periods) >= 1 else None
                vals = []
                for x_m, x_t, e_m in eval_batches:
                    pred = _convolve_batch(
                        x_m,
                        periods,
                        stddevs,
                        kernel_size=self.kernel_size,
                        boundary=self.boundary,
                        preserve_observed=True,
                        gap_fallback=self.gap_fallback,
                        max_fallback_iters=2,
                        fallback_fill_value=cohort_mean,
                        detrend_period=eff_det,
                    )
                    vals.append(
                        _compute_aic(
                            x_t,
                            pred,
                            e_m,
                            1 + len(periods) + (extra_p if eff_det is not None else 0),
                            self.likelihood,
                        )
                    )
                return float(np.mean(vals))

            return obs_obj

        if self.detrend_mode == "residual" and obs_cands:
            det_p = float(min(obs_cands))
            best_p, best_s = _two_layer_aic(_make_obs_obj(det_p), obs_cands, self.sigma_bounds, self.max_evals, seed)
            return {
                "periods": tuple(float(p) for p in best_p),
                "stddevs": tuple(float(s) for s in best_s),
                "cohort_mean": cohort_mean,
                "detrend_period": float(min(best_p)) if best_p else None,
            }

        raw_obj = _make_obs_obj(None)
        best_p, best_s = _two_layer_aic(raw_obj, obs_cands, self.sigma_bounds, self.max_evals, seed)
        best_aic = raw_obj(best_p, np.asarray(best_s, dtype=np.float64))
        chosen_detrend: float | None = None

        if self.detrend_mode == "auto" and obs_cands:
            det_cfgs: list[tuple[float, ...]] = []
            if best_p:
                det_cfgs.append(best_p)
            for p in obs_cands[:2]:
                if (p,) not in det_cfgs:
                    det_cfgs.append((p,))
            for idx_d, p_cfg in enumerate(det_cfgs):
                det_p = float(min(p_cfg))
                det_obj = _make_obs_obj(det_p)
                det_s, det_aic = _optimize_stddevs(
                    lambda s, p=p_cfg, fn=det_obj: fn(p, s),
                    1 + len(p_cfg),
                    self.sigma_bounds,
                    self.max_evals,
                    seed + 503 * (idx_d + 1),
                )
                if det_aic < best_aic - 1e-6:
                    best_aic = det_aic
                    best_p = p_cfg
                    best_s = det_s
                    chosen_detrend = det_p

        return {
            "periods": tuple(float(p) for p in best_p),
            "stddevs": tuple(float(s) for s in best_s),
            "cohort_mean": cohort_mean,
            "detrend_period": chosen_detrend,
        }

    def _fit_cross_feature(
        self,
        X_3d: np.ndarray,
        val_X_3d: np.ndarray | None,
        val_X_ori_3d: np.ndarray | None,
    ) -> None:
        n_samples, n_steps, n_features = X_3d.shape
        rng = np.random.default_rng(self.seed + 919)

        if val_X_3d is not None and val_X_ori_3d is not None:
            X_true, X_masked = val_X_ori_3d, val_X_3d
            eval_mask_3d = np.isnan(val_X_3d) & (~np.isnan(val_X_ori_3d))
            if X_true.shape[0] > self.max_fit_samples:
                pick = rng.choice(X_true.shape[0], size=self.max_fit_samples, replace=False)
                X_true, X_masked, eval_mask_3d = X_true[pick], X_masked[pick], eval_mask_3d[pick]
        else:
            X_true = (
                X_3d[rng.choice(n_samples, size=self.max_fit_samples, replace=False)]
                if n_samples > self.max_fit_samples
                else X_3d
            )
            obs_3d = ~np.isnan(X_true)
            syn = rng.random(X_true.shape) < 0.08
            if n_steps >= 6:
                blk = min(max(2, n_steps // 14), 12)
                for i in range(X_true.shape[0]):
                    for f in range(n_features):
                        if rng.random() < 0.6:
                            st = int(rng.integers(0, max(1, n_steps - blk + 1)))
                            syn[i, st : st + blk, f] = True
            eval_mask_3d = syn & obs_3d
            for i in range(X_true.shape[0]):
                for f in range(n_features):
                    o_idx = np.where(obs_3d[i, :, f])[0]
                    if o_idx.size < 2:
                        eval_mask_3d[i, :, f] = False
                    elif np.all(eval_mask_3d[i, o_idx, f]):
                        eval_mask_3d[i, o_idx[rng.integers(0, o_idx.size)], f] = False
            X_masked = X_true.copy()
            X_masked[eval_mask_3d] = np.nan

        n_sub = X_true.shape[0]
        X_temp = np.empty_like(X_true, dtype=np.float64)
        X_smooth = np.empty_like(X_true, dtype=np.float64)
        c_means_all, c_stds_all = [], []
        for f_idx, params in enumerate(self.feature_params_):
            vals_f = X_3d[:, :, f_idx][~np.isnan(X_3d[:, :, f_idx])]
            c_means_all.append(float(np.mean(vals_f)) if vals_f.size > 0 else 0.0)
            c_stds_all.append(max(float(np.std(vals_f)), 1e-6) if vals_f.size > 0 else 1.0)
            X_temp[:, :, f_idx] = _convolve_batch(
                X_masked[:, :, f_idx],
                params["periods"],
                params["stddevs"],
                kernel_size=self.kernel_size,
                boundary=self.boundary,
                preserve_observed=True,
                gap_fallback=self.gap_fallback,
                max_fallback_iters=2,
                fallback_fill_value=params["cohort_mean"],
                detrend_period=params.get("detrend_period"),
            )
            X_smooth[:, :, f_idx] = _convolve_batch(
                X_masked[:, :, f_idx],
                params["periods"],
                params["stddevs"],
                kernel_size=self.kernel_size,
                boundary=self.boundary,
                preserve_observed=False,
                gap_fallback=self.gap_fallback,
                max_fallback_iters=2,
                fallback_fill_value=params["cohort_mean"],
                detrend_period=params.get("detrend_period"),
            )

        fold_a = np.zeros((n_sub, n_steps), dtype=bool)
        if n_sub >= 2:
            fold_a[0::2, :] = True
        else:
            fold_a[:, : n_steps // 2] = True
        fold_b = ~fold_a

        for f_idx, params in enumerate(self.feature_params_):
            ev_mask = eval_mask_3d[:, :, f_idx] & (~np.isnan(X_true[:, :, f_idx]))
            if int(np.sum(ev_mask)) < 20 or not np.any(ev_mask & fold_a) or not np.any(ev_mask & fold_b):
                continue
            companions = _select_top_companions(X_3d, f_idx, max_companions=_MAX_COMPANIONS)
            if not companions:
                continue
            c_means = tuple(c_means_all[c] for c in companions)
            c_stds = tuple(c_stds_all[c] for c in companions)
            Z = _build_companion_features(X_masked, X_temp, X_smooth, companions, c_means, c_stds)
            y_true_2d, pred_temp_2d = X_true[:, :, f_idx], X_temp[:, :, f_idx]
            resid_2d = y_true_2d - pred_temp_2d
            k_temp = 1 + len(params["periods"]) + (1 if params.get("detrend_period") is not None else 0)
            temp_aic = _compute_aic(y_true_2d, pred_temp_2d, ev_mask, k_temp, self.likelihood)
            temp_mse = float(np.mean(resid_2d[ev_mask] ** 2))
            mask_a, mask_b = ev_mask & fold_a, ev_mask & fold_b
            Z_a, y_a, Z_b, y_b = Z[mask_a], resid_2d[mask_a], Z[mask_b], resid_2d[mask_b]

            best_alpha, best_mv_aic, best_mv_mse = _RIDGE_ALPHAS[-1], float("inf"), float("inf")
            for alpha in _RIDGE_ALPHAS:
                w_ab, b_ab, df_ab = _fit_ridge_closed_form(Z_a, y_a, alpha)
                w_ba, b_ba, df_ba = _fit_ridge_closed_form(Z_b, y_b, alpha)
                pred_oof = pred_temp_2d.copy()
                pred_oof[mask_b] += Z_b @ w_ab + b_ab
                pred_oof[mask_a] += Z_a @ w_ba + b_ba
                mv_aic = _compute_aic(
                    y_true_2d, pred_oof, ev_mask, k_temp + max(1, round(0.5 * (df_ab + df_ba))), self.likelihood
                )
                mv_mse = float(np.mean((y_true_2d[ev_mask] - pred_oof[ev_mask]) ** 2))
                if mv_aic < best_mv_aic:
                    best_alpha, best_mv_aic, best_mv_mse = float(alpha), mv_aic, mv_mse

            if self.cross_feature == "ridge" or (best_mv_aic < temp_aic - 1e-6 and best_mv_mse < 0.99 * temp_mse):
                w_full, b_full, _ = _fit_ridge_closed_form(Z[ev_mask], resid_2d[ev_mask], best_alpha)
                params["cross_feature"] = {
                    "enabled": True,
                    "companion_indices": companions,
                    "companion_means": c_means,
                    "companion_stds": c_stds,
                    "weights": tuple(float(v) for v in w_full),
                    "intercept": float(b_full),
                }

    def forward(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run PMSI imputation on a 3D float64 array ``inputs['X']``."""
        if not self.is_fitted_:
            raise RuntimeError("PMSI model must be fitted before calling predict() or impute().")
        X_3d = inputs["X"]
        if X_3d.shape[2] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {X_3d.shape[2]}.")
        if not np.isnan(X_3d).any():
            return {"imputed_data": X_3d.copy()}

        out = X_3d.copy()
        for f_idx, params in enumerate(self.feature_params_):
            slice_f = out[:, :, f_idx]
            if not np.isnan(slice_f).any():
                continue
            out[:, :, f_idx] = _convolve_batch(
                slice_f,
                periods=params["periods"],
                stddevs=params["stddevs"],
                kernel_size=self.kernel_size,
                boundary=self.boundary,
                preserve_observed=True,
                gap_fallback=self.gap_fallback,
                fallback_fill_value=params["cohort_mean"],
                detrend_period=params.get("detrend_period"),
            )

        enabled = [idx for idx, p in enumerate(self.feature_params_) if p.get("cross_feature", {}).get("enabled")]
        if enabled and self.n_features_ > 1 and self.cross_feature != "none":
            needed = sorted(
                {c for idx in enabled for c in self.feature_params_[idx]["cross_feature"]["companion_indices"]}
            )
            X_smooth = out.copy()
            for c_idx in needed:
                pc = self.feature_params_[c_idx]
                X_smooth[:, :, c_idx] = _convolve_batch(
                    X_3d[:, :, c_idx],
                    pc["periods"],
                    pc["stddevs"],
                    kernel_size=self.kernel_size,
                    boundary=self.boundary,
                    preserve_observed=False,
                    gap_fallback=self.gap_fallback,
                    fallback_fill_value=pc["cohort_mean"],
                    detrend_period=pc.get("detrend_period"),
                )
            temp_snapshot = out.copy()
            for f_idx in enabled:
                cf = self.feature_params_[f_idx]["cross_feature"]
                miss_f = np.isnan(X_3d[:, :, f_idx])
                if not np.any(miss_f):
                    continue
                Z = _build_companion_features(
                    X_3d,
                    temp_snapshot,
                    X_smooth,
                    cf["companion_indices"],
                    cf["companion_means"],
                    cf["companion_stds"],
                )
                delta = Z[miss_f] @ np.asarray(cf["weights"], dtype=np.float64) + float(cf["intercept"])
                out[:, :, f_idx][miss_f] = temp_snapshot[:, :, f_idx][miss_f] + np.where(np.isfinite(delta), delta, 0.0)

        return {"imputed_data": out}
