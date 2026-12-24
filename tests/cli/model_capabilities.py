"""Validate the public capability declarations without constructing models."""

import inspect
import re

from pypots.cli.utils import get_model_class, list_available_models
from pypots.model_docs import parse_model_docstring

SCOPE = {
    "forecasting": {
        "BTTF",
        "CSDI",
        "DLinear",
        "FiLM",
        "FITS",
        "GPT4TS",
        "LIFTS",
        "MICN",
        "MixLinear",
        "ModernTCN",
        "MOMENT",
        "SegRNN",
        "TEFN",
        "TimeLLM",
        "TimeMixer",
        "TimeMixerPP",
        "TimesNet",
        "Transformer",
        "TSICL",
    },
    "anomaly_detection": {"DLinear", "FiLM", "SegRNN", "iTransformer", "TimeMixer"},
    "classification": {"GRUD", "Raindrop", "SeFT", "TimesNet"},
    "clustering": {"CRLI", "VaDER"},
    "imputation": {"DLinear", "FiLM", "FITS", "LOCF", "SAITS", "SegRNN"},
    "representation": {"TS2Vec"},
}
SUPPORT = {"supported", "unsupported", "unknown"}
COMMON = {
    "training": {"from_scratch", "pretrained_finetune", "zero_shot", "fit_free"},
}
CHANNEL_CAPABILITIES = {
    "channel_mixing": SUPPORT | {"configurable"},
    "covariate_use": SUPPORT | {"configurable"},
}
CHANNEL_SCOPE = {
    "anomaly_detection": {"DLinear", "FiLM", "SegRNN"},
    "imputation": {"DLinear", "FiLM", "FITS", "SegRNN"},
}


def test_scoped_model_capabilities():
    for task, models in list_available_models().items():
        assert SCOPE[task] <= set(models)
        for name in models:
            doc = inspect.cleandoc(get_model_class(task, name).__doc__ or "")
            caps = parse_model_docstring(doc)["capabilities"]
            identity = f"{task}.{name}"
            if name not in SCOPE[task]:
                assert caps == {}, identity
                continue
            vocabulary = COMMON.copy()
            if task == "forecasting" or name in CHANNEL_SCOPE.get(task, ()):
                vocabulary.update(CHANNEL_CAPABILITIES)
            if task == "forecasting":
                vocabulary["target_subset"] = SUPPORT
                vocabulary["input_missingness"] = {"joint", "configurable", "ignored", "unqualified"}
            assert set(caps) == set(vocabulary), identity
            sections = re.findall(
                r"^Capabilities\n-{3,}\n(.*?)(?=^[A-Z][\w ]*\n-{3,}$|\Z)", doc, re.MULTILINE | re.DOTALL
            )
            assert len(sections) == 1, identity
            headings = [line for line in sections[0].splitlines() if line and not line[0].isspace()]
            assert len(headings) == len(vocabulary), identity
            for key, allowed in vocabulary.items():
                entry = caps[key]
                assert entry["value"], (identity, key)
                if allowed is not None:
                    assert entry["value"] in allowed, (identity, key, entry)
                    assert entry["note"], (identity, key)


def test_capability_parser_handles_sections_and_roles():
    parsed = parse_model_docstring("""Model summary.

    Capabilities
    ------------
    training : from_scratch
        Uses :class:`~pypots.data.BaseDataset`.
    target_subset : supported

    Parameters
    ----------
    n_steps : int
        History length.
    """)
    assert parsed["capabilities"] == {
        "training": {"value": "from_scratch", "note": "Uses BaseDataset."},
        "target_subset": {"value": "supported", "note": ""},
    }
    assert parsed["parameters"]["n_steps"]["type"] == "int"


def test_forecast_input_profiles_match_backtest():
    from pypots.forecasting.backtest import resolve_forecast_inputs

    for name in SCOPE["forecasting"]:
        doc = get_model_class("forecasting", name).__doc__
        declared = parse_model_docstring(doc)["capabilities"]["input_missingness"]["value"]
        if declared == "configurable":
            if name == "MOMENT":
                options = [{"transformer_backbone": "t5-small"}, {"transformer_backbone": "AutonLab/MOMENT-1-small"}]
                modes = {"joint", "unqualified"}
            else:
                option = "use_norm" if name.startswith("TimeMixer") else "apply_nonstationary_norm"
                options = [{}, {option: False}]
                modes = {"normalization_only", "ignored"}
            assert {resolve_forecast_inputs(name, {"model": opts})["input_missingness"] for opts in options} == modes
        else:
            assert resolve_forecast_inputs(name, {"model": {}})["input_missingness"] == declared
