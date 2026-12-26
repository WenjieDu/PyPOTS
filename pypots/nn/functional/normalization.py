"""
Store normalization functions for neural networks.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch


def nonstationary_norm(
    X: torch.Tensor,
    missing_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalization from Non-stationary Transformer. Please refer to :cite:`liu2022nonstationary` for more details.

    When an observation mask is supplied, mean and variance are computed over observed time steps
    separately for each feature; masked positions remain zero.

    Parameters
    ----------
    X : torch.Tensor
        Input data to be normalized. Shape: (n_samples, n_steps (seq_len), n_features).

    missing_mask : torch.Tensor, optional
        Missing mask has the same shape as X. 1 indicates observed and 0 indicates missing.

    Returns
    -------
    X_enc : torch.Tensor
        Normalized data. Shape: (n_samples, n_steps (seq_len), n_features).

    means : torch.Tensor
        Means values for de-normalization. Shape: (n_samples, n_features) or (n_samples, 1, n_features).

    stdev : torch.Tensor
        Standard deviation values for de-normalization. Shape: (n_samples, n_features) or (n_samples, 1, n_features).

    """
    if torch.isnan(X).any():
        if missing_mask is None:
            missing_mask = (~torch.isnan(X)).to(X.dtype)
            X = torch.nan_to_num(X, nan=0.0)
        else:
            raise ValueError("missing_mask is given but X still contains nan values.")

    if missing_mask is None:
        means = X.mean(1, keepdim=True).detach()
        X_enc = X - means
        variance = torch.var(X_enc, dim=1, keepdim=True, unbiased=False) + 1e-9
        stdev = torch.sqrt(variance).detach()
    else:
        # for data contain missing values, add a small number to avoid dividing by 0
        X_masked = X.masked_fill(missing_mask == 0, 0)
        missing_sum = torch.sum(missing_mask == 1, dim=1, keepdim=True) + 1e-9
        # the statistics are constants for the model, as in the unmasked branch and the original implementation
        means = (torch.sum(X_masked, dim=1, keepdim=True) / missing_sum).detach()
        X_enc = X_masked - means
        X_enc = X_enc.masked_fill(missing_mask == 0, 0)
        variance = torch.sum(X_enc * X_enc, dim=1, keepdim=True) + 1e-9
        stdev = torch.sqrt(variance / missing_sum).detach()

    X_enc /= stdev
    return X_enc, means, stdev


def nonstationary_denorm(
    X: torch.Tensor,
    means: torch.Tensor,
    stdev: torch.Tensor,
) -> torch.Tensor:
    """De-Normalization from Non-stationary Transformer. Please refer to :cite:`liu2022nonstationary` for more details.

    Restores scale and mean from the per-feature statistics returned by nonstationary_norm, including
    mask-aware statistics when used. The output feature axis must be compatible with those statistics.

    Parameters
    ----------
    X : torch.Tensor
        Input data to be de-normalized. Shape: (n_samples, n_steps (seq_len), n_features).

    means : torch.Tensor
        Means values for de-normalization . Shape: (n_samples, n_features) or (n_samples, 1, n_features).

    stdev : torch.Tensor
        Standard deviation values for de-normalization. Shape: (n_samples, n_features) or (n_samples, 1, n_features).

    Returns
    -------
    X_denorm : torch.Tensor
        De-normalized data. Shape: (n_samples, n_steps (seq_len), n_features).

    """
    assert len(X) == len(means) == len(stdev), (
        "Input data and normalization parameters should have the same number of samples."
    )
    if len(means.shape) == 2:
        means = means.unsqueeze(1)
    if len(stdev.shape) == 2:
        stdev = stdev.unsqueeze(1)

    X = X * stdev  # (stdev.repeat(1, n_steps, 1))
    X = X + means  # (means.repeat(1, n_steps, 1))
    return X


_STATISTICS = "_window_statistics"
_IMPUTED = {"imputation", "imputation_samples", "RNN_imputed_data"}
# Every output of a model that is on the scale of its input data.
_RESTORED = _IMPUTED | {
    *("reconstruction", "forecasting", "forecasting_samples"),
    *("f_reconstruction", "b_reconstruction"),  # BRITS and CSAI
    *("RNN_estimation", "FCN_estimation"),  # M-RNN
    *("X_tilde_1", "X_tilde_2", "X_tilde_3"),  # SAITS
}


def _normalize_inputs(module, args):
    """Put the data in the inputs of a core module on the scale of their window, in a new dictionary."""
    inputs = dict(args[0])
    features_first = "cond_mask" in inputs  # CSDI
    history = inputs.get("forward", inputs)  # the bidirectional RNNs nest their inputs by direction
    mask = history["cond_mask" if features_first else "missing_mask"]
    X = history["X"] if "X" in history else history["X_ori"]

    def steps_first(values):
        return values.transpose(1, 2) if features_first else values

    # the mask keeps the hidden values of X_ori out of the statistics
    X, visible = steps_first(X), steps_first(mask)
    _, means, stdev = nonstationary_norm(X, visible)
    # With one distinct observed value, nonstationary_norm divides by a tiny floor. The loss is on the normalized
    # scale, so a hidden value of such a window would weigh thousands of times more than others: divide by 1 instead.
    highest = X.masked_fill(visible == 0, -torch.inf).amax(1, keepdim=True)
    lowest = X.masked_fill(visible == 0, torch.inf).amin(1, keepdim=True)
    stdev = stdev.masked_fill(highest <= lowest, 1)

    def scale(values, known=None):
        values = steps_first(values)
        n_features = values.shape[-1]
        values = steps_first((values - means[..., :n_features]) / stdev[..., :n_features])
        return values if known is None else values.masked_fill(known == 0, 0)

    for key, known in (
        ("X", mask),
        ("X_ori", mask + inputs.get("indicating_mask", 0)),
        ("X_pred", inputs.get("X_pred_missing_mask")),
        ("X_filledLOCF", None),
    ):
        if key in inputs:
            inputs[key] = scale(inputs[key], known)
    if "empirical_mean" in inputs:  # one value per feature
        inputs["empirical_mean"] = scale(inputs["empirical_mean"].unsqueeze(1)).squeeze(1)
    for direction in ("forward", "backward"):
        if direction in inputs:
            nested = inputs[direction] = dict(inputs[direction])
            observed = nested["missing_mask"]
            nested["X"] = scale(nested["X"], observed)
            if "last_obs" in nested:  # 0 before the first observation
                nested["last_obs"] = scale(nested["last_obs"], observed.cumsum(1) - observed)

    inputs[_STATISTICS] = (X, visible, means, stdev)
    return inputs, *args[1:]


def _denormalize_outputs(module, args, results):
    """Put the outputs of a core module back on the scale of the data."""
    X, visible, means, stdev = args[0][_STATISTICS]
    results = dict(results)
    for key in _RESTORED & results.keys():
        values = results[key]
        observed = [X, visible, means, stdev]
        if values.dim() == 4:  # [n_samples, n_sampling_times, n_steps, n_features]
            observed = [item.unsqueeze(1) for item in observed]
        given, seen, center, spread = observed
        n_features = values.shape[-1]
        values = nonstationary_denorm(values, center[..., :n_features], spread[..., :n_features])
        if key in _IMPUTED:  # exactly the observed values, without rounding
            values = torch.where(seen == 1, given, values)
        results[key] = values
    return results


def normalize_windows(model: torch.nn.Module) -> None:
    """Let a model remove the mean and standard deviation of each input window and restore them in its output.

    The statistics come from the values that the model may see, separately for each feature. The hooks leave the
    inputs of the caller unchanged. A training loss or validation metric that the model computes in its forward pass is
    on the normalized scale, whereas the models with their own implementation of this step compute it on the original
    scale, as their official code does. The pretraining loss of TSLANet compares patch embeddings and has no such scale.
    An error computed from the returned values, such as the validation error of USGAN, is on the original scale.

    Parameters
    ----------
    model : torch.nn.Module
        The core module of an imputation, forecasting or anomaly detection model. It takes a dictionary of inputs as
        its first positional argument and returns a dictionary of results.

    """
    model.register_forward_pre_hook(_normalize_inputs)
    model.register_forward_hook(_denormalize_outputs)


def resolve_use_norm(use_norm: bool | None, apply_nonstationary_norm: bool) -> bool:
    """Read the window normalization option of a model that also accepts its former name ``use_norm``."""
    if use_norm is False and apply_nonstationary_norm:
        raise ValueError(
            "use_norm=False contradicts apply_nonstationary_norm=True. use_norm is the former name of "
            "apply_nonstationary_norm: pass only the latter."
        )
    return bool(use_norm or apply_nonstationary_norm)
