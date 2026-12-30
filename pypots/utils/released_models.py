"""Which saved model files still give their results. Files of PyPOTS 2.1 and earlier carry no metadata."""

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
# The models above aside, these had the option in PyPOTS 2.1, off by default. The others could not normalize at all.
COULD_NORMALIZE = {"ModernTCN", "TimeMixer", "TimesNet"}
WINDOW_NORMALIZATION = "apply_nonstationary_norm"


def _refuse_other_setting(name, key, then, now):
    raise refusal(
        ValueError(
            f"This {name} was trained with {key}={then}, but the instance has {key}={now}. Create {name} with "
            f"{key}={then} and load the file again."
        ),
        "MODEL_COMPUTATION_CHANGED",
        variant="settings",
        details={"parameter": key},
    )


def _constructor_config(model):
    return (getattr(model, "_artifact_constructor", None) or {}).get("config", {})


def check_window_normalization(model, trained):
    """Refuse a file whose recorded settings TRAINED normalize the window and MODEL does not, or the reverse.

    The weights load either way, but the predictions would be wrong.
    """
    now = _constructor_config(model)
    if WINDOW_NORMALIZATION not in now or trained is None:
        return
    then, now = (bool(config.get(WINDOW_NORMALIZATION) or config.get("use_norm")) for config in (trained, now))
    if then != now:
        _refuse_other_setting(type(model).__name__, WINDOW_NORMALIZATION, then, now)


def check_released_file(model, loaded_file):
    """Refuse a file of PyPOTS 2.1 or earlier if MODEL would compute something else with its weights."""
    saved = loaded_file if isinstance(loaded_file, dict) else {}
    task, name = model_task(type(model)), type(model).__name__
    remedy = f"Train {name} again, or use this file with PyPOTS {saved.get('pypots_version', '2.1')}."
    if name not in RETRAIN.get(task, ()):
        now = _constructor_config(model)
        then = dict(saved.get("hyperparameters") or {})
        if name not in COULD_NORMALIZE:
            then.setdefault(WINDOW_NORMALIZATION, False)
        # The weights load with either value of these settings, but the predictions differ.
        settings = [key for key in (WINDOW_NORMALIZATION, "channel_independence") if key in now]
        for key in settings:
            if key in then and now[key] != then[key]:
                _refuse_other_setting(name, key, then[key], now[key])
        key, value = RETRAIN_WITH.get((task, name), (None, None))
        if key is None or now.get(key) != value:
            # False was the default of both, so an instance with False agrees with a file that states nothing.
            unknown = [key for key in settings if key not in then and now[key]]
            if unknown:
                logger.warning(
                    f"‼️ The file does not say whether {name} was trained with {' and '.join(unknown)}. The default was "
                    "False in PyPOTS 2.1 and this instance has True. The predictions are only right with the setting of "
                    "the training."
                )
            return
        if key not in then:
            remedy += f" If it was trained with {key}={not value}, create {name} with that and load the file again."
    raise refusal(
        ValueError(
            f"{name} was corrected after PyPOTS 2.1 and computes differently now, so the weights in this file no longer "
            f"fit it. {remedy}"
        ),
        "MODEL_COMPUTATION_CHANGED",
        variant="retrain",
    )
