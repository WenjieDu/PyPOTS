"""Data-shape heuristics for model and training configuration."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math

from .cli.utils import generate_model_config_template

# The authors of these models normalize each input window, in the paper or in the official code.
_NORMALIZED_BY_AUTHORS = {
    *("FITS", "FILM", "KOOPA", "MODERNTCN", "PATCHTST", "TEFN", "TIMEMIXER", "TIMEMIXERPP", "TIMESNET", "TSLANET"),
}


def _timemixerpp_scales(n_steps, most):
    """Coarser scales of TimeMixer++, each exactly half of the finer one (Appendix A: 3 for long series, 1 for short)."""
    return max((s for s in range(1, most + 1) if n_steps % 2**s == 0 and n_steps > 2**s), default=1)


def _micn_kernels(n_steps):
    """The two scales of MICN: 12 and 16 (paper Appendix A.2), and in the same proportion for short windows."""
    longer = min(16, max(2, n_steps // 2))
    return [3 * longer // 4, longer]


def _reconstruction_defaults(name, n_steps, d_model, attention):
    """Settings that imputation and anomaly detection share, since both reconstruct their input window.

    Most of these papers report forecasting only, so the values are starting points and not tuned for these tasks.
    Lengths measured in time steps are generally capped at half the window.
    """
    half = max(1, n_steps // 2)
    heads = {"n_heads": attention["n_heads"]}
    if name == "AUTOFORMER":
        # Paper §4 uses c from 1 to 3 and the official scripts use 3; run.py uses a moving average of 25.
        return {**heads, "factor": 3, "moving_avg_window_size": min(25, half | 1)}
    if name in ("BRITS", "GRUD", "MRNN", "USGAN"):
        # The US-GAN paper gives every recurrent imputer of its comparison 64 hidden units, and so does the GRU-D paper
        # to its plain GRU on PhysioNet. The M-RNN paper states no size.
        return {"rnn_hidden_size": 64}
    if name == "CROSSFORMER":
        # Paper Appendix A.3.1: 10 routers and 4 heads. main_crossformer.py: segments of 6, merged in pairs.
        return {"n_heads": 4, "factor": 10, "seg_len": min(6, half), "win_size": 2}
    if name == "DLINEAR":
        return {"moving_avg_window_size": 3}
    if name == "ETSFORMER":
        # Paper Table 5: 2 encoder layers, 2 decoder stacks, 8 heads and K up to 3. K cannot exceed the frequencies.
        return {**heads, "n_encoder_layers": 2, "n_decoder_layers": 2, "top_k": min(3, (n_steps - 1) // 2)}
    if name == "FEDFORMER":
        # Appendix E.5 uses a learned mixture. Keep the single-window fallback if no paper filter fits.
        windows = [size for size in (7, 12, 14, 24, 48) if size <= n_steps]
        return {**heads, "moving_avg_window_size": windows or min(25, half | 1)}
    if name == "FILM":
        # The paper's order of 256 compresses long histories (§3.1). Here the output is as long as the input, so a
        # lower order leaves the compression that reconstruction needs.
        return {"window_size": [16], "multiscale": [1, 2]}
    if name == "IMPUTEFORMER":
        # Paper Appendix A.2.1: input projection 32, node embedding 64, projected size 6. Official configs: 4 heads.
        return {"d_input_embed": 32, "d_learnable_embed": 64, "d_proj": min(6, half), "n_temporal_heads": 4}
    if name == "INFORMER":
        # The paper's sensitivity study settles on a sampling factor of 5.
        return {**heads, "factor": 5}
    if name == "KOOPA":
        # Paper Appendix C: segments of half the window and 3 blocks, and little effect of the other sizes. Those are the
        # defaults of Time-Series-Library.
        return {"n_seg_steps": half, "d_dynamic": 128, "d_hidden": 64, "n_hidden_layers": 2, "n_blocks": 3}
    if name == "MICN":
        return {"conv_kernel": _micn_kernels(n_steps)}
    if name == "MODERNTCN":
        # Paper Appendix C.3, on imputation: 1 block, 128 channels, FFN ratio 1, kernels of 71 and 5, and patches of one
        # step, which keep missing and observed steps apart. The downsampling ratio needs a second stage to matter.
        return {
            "patch_size": 1,
            "patch_stride": 1,
            "downsampling_ratio": 2,
            "ffn_ratio": 1,
            "num_blocks": [1],
            "large_size": [71],
            "small_size": [5],
            "dims": [128],
        }
    if name == "NONSTATIONARYTRANSFORMER":
        # Paper §4, implementation details: a two-layer projector with hidden sizes of 64, 128 or 256.
        return {**heads, "d_projector_hidden": [128, 128], "n_projector_hidden_layers": 2}
    if name == "PATCHTST":
        # Paper §4.1: patches of 16 steps with a stride of 8. The official model applies no attention dropout.
        patch = min(16, half)
        return {**attention, "patch_size": patch, "patch_stride": max(1, patch // 2), "attn_dropout": 0}
    if name == "PYRAFORMER":
        # Paper Table 5: 4 scales, 4 children per node and 3 adjacent nodes. Time-Series-Library uses pairs for
        # short series.
        scales = sum(4**scale <= n_steps for scale in (1, 2, 3))
        return {**heads, "window_size": [4] * scales if scales > 1 else [2], "inner_size": 3}
    if name == "REFORMER":
        # Time-Series-Library uses buckets of 4, 4 hash rounds and attention in both directions. The paper's
        # buckets of 64 suit thousands of steps. Twice the bucket size must divide the window.
        bucket = min((b for b in range(1, half + 1) if half % b == 0), key=lambda b: (abs(b - 4), -b))
        return {**heads, "bucket_size": bucket, "n_hashes": 4, "causal": False}
    if name in ("SCINET", "REVIN_SCINET"):
        # Paper ablation study and run_ETTh.py: 1 stack, 3 levels, and a hidden size of 1 that multiplies the input
        # width. Each level halves the window. The RevIN paper keeps the settings of SCINet (Appendix A.12).
        levels = max((level for level in (1, 2, 3) if n_steps % 2**level == 0), default=1)
        return {"n_stacks": 1, "n_levels": levels, "n_groups": 1, "n_decoder_layers": 1, "d_hidden": 1}
    if name == "SEGRNN":
        return {"seg_len": next(length for length in (8, 4, 2, 1) if n_steps % length == 0)}
    if name == "STEMGNN":
        # Paper §4.3: two blocks, the second for the residual of the first.
        return {"n_stacks": 2}
    if name == "TCN":
        # Paper §5: enough levels for the receptive field to cover the window, here with the kernel of 7 that Table 2 uses
        # for sequences of pixels. The hidden sizes there follow the task, so the shared width applies.
        kernel = min(7, max(2, n_steps))
        levels = math.ceil(math.log2((n_steps - 1) / (2 * (kernel - 1)) + 1))
        return {"n_levels": max(1, levels), "d_hidden": d_model, "kernel_size": kernel}
    if name == "TIDE":
        # Paper Appendix B.2: a temporal width of 4, 256 to 1024 hidden units and a temporal decoder of 16 to 128. For
        # imputation, Time-Series-Library uses 256 hidden units.
        return {"d_hidden": 256, "d_feature_encode": 4, "d_temporal_decoder_hidden": 64}
    if name == "TIMEMIXERPP":
        # The official scripts use widths of 16 and 64, and run_main.py 4 heads and 3 periods. The channel attention
        # splits the coarsest scale into heads. run_main.py's 6 kernels triple the cost of the 3 used here.
        scales = _timemixerpp_scales(n_steps, 3)
        coarsest = max(1, n_steps // 2**scales)
        return {
            "d_model": 16,
            "d_ffn": 64,
            "n_heads": min(4, coarsest),
            "n_kernels": 3,
            "top_k": max(1, min(3, coarsest // 2)),
            "downsampling_layers": scales,
        }
    if name == "TSLANET":
        # Paper Appendix D.1: patches overlap by half. The official scripts use patches of 8 to 64 steps and widths of 64
        # or 128 to forecast. On synthetic windows of 48 steps, patches of 8 imputed better than patches of 16. A stride
        # that divides the window leaves no step out.
        stride = max(stride for stride in (1, 2, 3, 4) if n_steps % stride == 0 and (stride == 1 or 2 * stride <= half))
        return {"patch_size": 2 * stride, "d_embedding": d_model}
    if name in ("TRANSFORMER", "ITRANSFORMER"):
        return attention
    return {}


def _classification_defaults(name, n_steps, n_features, d_model, attention):
    """Settings of the classifiers that the common ones leave open."""
    if name == "CSAI":
        # Paper §V-C: 108 recurrent units. It masks 5 to 20% of the values, sparse features less often, as a factor below
        # 1 does. It states no loss weights: these and the factor come from the PyPOTS example, and 64 channels are the
        # default of the encoder that takes them.
        return {
            "rnn_hidden_size": 108,
            "imputation_weight": 0.7,
            "consistency_weight": 0.3,
            "classification_weight": 1.0,
            "removal_percent": 0.1,
            "increase_factor": 0.1,
            "step_channels": 64,
        }
    if name == "GRUD":
        # Paper, implementation details: 64 hidden units on PhysioNet for the plain GRU, and a similar size for GRU-D.
        return {"rnn_hidden_size": 64}
    if name == "RAINDROP":
        # Paper Appendix A.6 and Raindrop.py: each sensor gets a width of 4, with 2 heads and an FFN of twice the width.
        return {"d_model": 4 * n_features, "d_ffn": 8 * n_features, "n_heads": 2}
    if name == "SEFT":
        # The official hyperparameter search fixes 4 heads.
        return {"n_heads": 4}
    if name in ("AUTOFORMER", "ITRANSFORMER", "PATCHTST"):
        # Only the output head differs from imputation.
        return _reconstruction_defaults(name, n_steps, d_model, attention)
    return {}


def recommend_hyperparams(
    task,
    model_name,
    n_steps,
    n_features,
    n_samples,
    missing_rate=0.0,
    n_classes=None,
    n_pred_steps=None,
    n_pred_features=None,
):
    """Generate recommended hyperparameters based on data properties.

    Returns a config dict ready for YAML serialization.
    """
    # determine data scale
    if n_features <= 10:
        scale = "small"
    elif n_features <= 50:
        scale = "medium"
    else:
        scale = "large"

    # base recommendations by scale
    scale_defaults = {
        "small": {"d_model": 64, "n_layers": 2, "d_ffn": 128, "dropout": 0.1},
        "medium": {"d_model": 128, "n_layers": 2, "d_ffn": 256, "dropout": 0.1},
        "large": {"d_model": 256, "n_layers": 3, "d_ffn": 512, "dropout": 0.2},
    }
    defaults = scale_defaults[scale]

    d_model = defaults["d_model"]
    n_layers = defaults["n_layers"]
    d_ffn = defaults["d_ffn"]
    dropout = defaults["dropout"]

    # compute n_heads: largest divisor of d_model that is <= 8
    n_heads = 1
    for h in [8, 4, 2, 1]:
        if d_model % h == 0:
            n_heads = h
            break

    d_k = d_model // n_heads
    d_v = d_model // n_heads

    # training parameters
    batch_size = min(32, max(8, n_samples // 8))
    # round to nearest power of 2
    batch_size = 2 ** max(3, min(5, int(batch_size).bit_length() - 1))

    if n_samples < 500:
        epochs = 200
        patience = 20
    elif n_samples < 5000:
        epochs = 100
        patience = 15
    else:
        epochs = 50
        patience = 10

    # adjust for high missing rate
    if missing_rate > 0.5:
        epochs = int(epochs * 1.5)
        patience = int(patience * 1.5)

    config = generate_model_config_template(task, model_name)

    # Fill the shared template with recommendations for this constructor.
    model_config = {}

    model_name_upper = model_name.upper()

    if model_name_upper == "SAITS":
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "d_model": d_model,
                "n_heads": n_heads,
                "d_k": d_k,
                "d_v": d_v,
                "d_ffn": d_ffn,
                "dropout": dropout,
            }
        )

    elif model_name_upper == "TIMESNET":
        top_k = min(3, n_steps // 4) if n_steps > 8 else 1
        n_kernels = 6
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "top_k": top_k,
                "d_model": d_model,
                "d_ffn": d_ffn,
                "n_kernels": n_kernels,
                "dropout": dropout,
            }
        )
        if task == "classification" and n_classes is not None:
            model_config["n_classes"] = n_classes

    elif model_name_upper == "TEFN":
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_fod": 2,
            }
        )

    elif model_name_upper == "CRLI":
        n_clusters = n_classes if n_classes else 3
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_clusters": n_clusters,
                "n_generator_layers": n_layers,
                "rnn_hidden_size": d_model,
                "rnn_cell_type": "GRU",
                "lambda_kmeans": 1.0,
            }
        )

    elif model_name_upper == "TIMEMIXER":
        downsampling_layers = min(3, max(1, int(n_steps).bit_length() - 3))
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "d_model": d_model,
                "d_ffn": d_ffn,
                "top_k": min(3, n_steps // 4) if n_steps > 8 else 1,
                "dropout": dropout,
                "downsampling_layers": downsampling_layers,
                "downsampling_window": 2,
            }
        )
        if task == "anomaly_detection":
            model_config["anomaly_rate"] = 0.05

    else:
        # generic fallback — include common params
        model_config.update(
            {
                "n_steps": n_steps,
                "n_features": n_features,
                "n_layers": n_layers,
                "d_model": d_model,
                "d_ffn": d_ffn,
                "dropout": dropout,
            }
        )
        if n_classes is not None:
            model_config["n_classes"] = n_classes

    if model_name_upper in ("DLINEAR", "FILM"):
        model_config.pop("d_model", None)  # deprecated and unused since the channel-wise embedding
    elif model_name_upper == "TIDE":
        model_config["d_model"] = None  # TiDE's constructor still requires the unused argument.

    attention = {"n_heads": n_heads, "d_k": d_k, "d_v": d_v}
    if task in ("imputation", "anomaly_detection"):
        model_config.update(_reconstruction_defaults(model_name_upper, n_steps, d_model, attention))
    elif task == "classification":
        model_config.update(_classification_defaults(model_name_upper, n_steps, n_features, d_model, attention))

    if task == "forecasting":
        # The horizon defines the task: without it, leave its placeholder and those of the arguments derived from it.
        horizon = n_pred_steps is not None
        if horizon:
            term = "short" if n_pred_steps <= 24 else "long"
            model_config.update(n_pred_steps=n_pred_steps, n_pred_features=n_pred_features or n_features)
        if model_name_upper == "DLINEAR":
            model_config["moving_avg_window_size"] = 3
        elif model_name_upper == "MIXLINEAR":
            model_config["lpf"] = min(2, math.ceil(n_steps / config["model"]["period_len"]))
        elif model_name_upper == "TIMEMIXER" and horizon:
            model_config["term"] = term
        elif model_name_upper == "FITS":
            # n_steps // 2 stays within the upsampled FFT limit for any horizon
            model_config["cut_freq"] = min(16, max(1, n_steps // 2))
        elif model_name_upper == "SEGRNN" and horizon:
            model_config["seg_len"] = 2 if n_steps % 2 == n_pred_steps % 2 == 0 else 1
        elif model_name_upper == "FILM":
            # FiLM §3.1 and Table 7: order 256 and history scales of 1, 2, and 4 forecast horizons.
            model_config["window_size"] = [256]
            if horizon:
                model_config["multiscale"] = [1, *(scale for scale in (2, 4) if scale * n_pred_steps <= n_steps)]
        elif model_name_upper == "MICN":
            model_config["conv_kernel"] = _micn_kernels(n_steps)
        elif model_name_upper == "MODERNTCN":
            # ModernTCN Appendix C.1 gives the single-stage defaults. The PyPOTS test uses downsampling ratio 2.
            model_config.update(
                patch_size=min(8, n_steps),
                patch_stride=min(4, n_steps),
                downsampling_ratio=2,
                ffn_ratio=8,
                num_blocks=[1],
                large_size=[51],
                small_size=[5],
                dims=[64],
            )
        elif model_name_upper == "TIMEMIXERPP":
            # TimeMixer++ Appendix A and tests/forecasting/timemixerpp.py: cap K at the coarsest non-DC bins.
            model_config.update(n_heads=1, n_kernels=3)
        if model_name_upper == "TIMEMIXERPP" and horizon:
            downsampling_layers = _timemixerpp_scales(n_steps, 1 if term == "short" else 3)
            coarsest_steps = n_steps // 2**downsampling_layers
            model_config.update(
                term=term,
                top_k=max(1, min(5, coarsest_steps // 2)),
                downsampling_layers=downsampling_layers,
            )
        elif model_name_upper == "TRANSFORMER":
            # Attention Is All You Need §§3.1–3.2: six layers per stack and head widths d_model / n_heads.
            model_config.update(n_encoder_layers=6, n_decoder_layers=6, n_heads=n_heads, d_k=d_k, d_v=d_v)

    if model_name_upper in _NORMALIZED_BY_AUTHORS and task in ("imputation", "forecasting", "anomaly_detection"):
        model_config["apply_nonstationary_norm"] = True

    training_config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "saving_path": f"./results/{model_name.lower()}",
        "model_saving_strategy": "best",
    }
    if model_name_upper == "STEMGNN":
        config["model"].pop("leaky_rate", None)  # Eq. 3 uses scaled dot-product attention.
    if model_name_upper == "MRNN":
        # The default of main_mrnn.py. At the 0.001 of PyPOTS it hardly learns within these epochs.
        training_config["optimizer"] = {"name": "Adam", "lr": 0.01}
    config["model"].update({key: value for key, value in model_config.items() if key in config["model"]})
    config["training"].update({key: value for key, value in training_config.items() if key in config["training"]})
    return config
