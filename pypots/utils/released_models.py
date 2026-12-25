"""Which model files of PyPOTS 2.1 and earlier still give their results. Such files carry no metadata."""

from .artifact_registry import model_task
from .logging import logger
from .refusals import refusal

# These models compute differently since PyPOTS 2.1, so weights that an earlier version trained no longer fit them.
# TSICL is not listed: its weights come from its authors, and the corrected model uses them as they were trained.
RETRAIN = {
    "anomaly_detection": {
        *("Autoformer", "Crossformer", "DLinear", "ETSformer", "FEDformer", "FiLM", "Informer"),
        *("NonstationaryTransformer", "PatchTST", "Pyraformer", "Reformer", "TEFN", "TimeMixerPP", "iTransformer"),
    },
    "classification": {"Autoformer", "CSAI", "GRUD", "PatchTST", "SeFT", "TEFN", "iTransformer"},
    "clustering": {"CRLI", "VaDER"},
    "forecasting": {
        *("DLinear", "FITS", "FiLM", "GPT4TS", "MICN", "MixLinear", "TEFN", "TimeMixer", "TimeMixerPP", "Transformer"),
    },
    "imputation": {
        *("Autoformer", "CSAI", "Crossformer", "DLinear", "ETSformer", "FEDformer", "FITS", "FiLM", "FreTS", "GRUD"),
        *("Informer", "Koopa", "MICN", "MRNN", "NonstationaryTransformer", "PatchTST", "Pyraformer", "Reformer"),
        *("RevIN_SCINet", "SegRNN", "StemGNN", "TEFN", "TSLANet", "TiDE", "TimeMixer", "TimeMixerPP", "iTransformer"),
    },
}
# These changed only with this value of a setting.
RETRAIN_WITH = {
    ("anomaly_detection", "TimeMixer"): ("channel_independence", False),
    ("imputation", "ModernTCN"): ("apply_nonstationary_norm", True),
    ("imputation", "TimesNet"): ("apply_nonstationary_norm", True),
}
# Off by default until PyPOTS 2.1, on since then. The weights load either way, but the predictions differ.
NEW_DEFAULTS = ("apply_nonstationary_norm", "channel_independence", "use_norm")


def check_released_file(model, loaded_file):
    """Refuse a file of PyPOTS 2.1 or earlier if MODEL would compute something else with its weights."""
    saved = loaded_file if isinstance(loaded_file, dict) else {}
    task, name = model_task(type(model)), type(model).__name__
    remedy = f"Train {name} again, or use this file with PyPOTS {saved.get('pypots_version', '2.1')}."
    if name not in RETRAIN.get(task, ()):
        now = (getattr(model, "_artifact_constructor", None) or {}).get("config", {})
        then = saved.get("hyperparameters") or {}
        for key in NEW_DEFAULTS:
            if key in now and key in then and now[key] != then[key]:
                raise refusal(
                    ValueError(
                        f"This {name} was trained with {key}={then[key]}, but the instance has {key}={now[key]}. Create "
                        f"{name} with {key}={then[key]} and load the file again."
                    ),
                    "MODEL_COMPUTATION_CHANGED",
                    variant="settings",
                    details={"parameter": key},
                )
        unknown = [key for key in NEW_DEFAULTS if key in now and key not in then]
        key, value = RETRAIN_WITH.get((task, name), (None, None))
        if key is None or now.get(key) != value:
            if unknown:
                logger.warning(
                    f"‼️ The file does not say whether {name} was trained with {' and '.join(unknown)}. The default was "
                    "False until PyPOTS 2.1 and is True now. The predictions are only right with the setting of the "
                    "training."
                )
            return
        if key in unknown:
            remedy += f" If it was trained with {key}={not value}, create {name} with that and load the file again."
    raise refusal(
        ValueError(
            f"{name} was corrected after PyPOTS 2.1 and computes differently now, so the weights in this file no longer "
            f"fit it. {remedy}"
        ),
        "MODEL_COMPUTATION_CHANGED",
        variant="retrain",
    )
