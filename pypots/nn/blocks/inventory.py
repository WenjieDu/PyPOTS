"""Inventory of module classes in ``pypots.nn.modules`` and their catalog status.

Every class that defines ``forward()`` in a non-``_indev`` package of ``pypots/nn/modules`` is either catalogued (a
catalog entry targets it), excluded (listed in ``EXCLUDED`` with a reason) or pending (not yet triaged, listed in
``PENDING``). Classes are identified as ``package.Class``. Discovery parses source files and imports nothing.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import ast
from pathlib import Path

from .catalog import CATALOG

_MODULES_ROOT = Path(__file__).resolve().parents[1] / "modules"

EXCLUDED = {
    "transformer.TransformerDecoder": "Needs two inputs (decoder input and encoder memory); waits for spec v2 graph wiring.",
    "transformer.TransformerDecoderLayer": "Needs two inputs (decoder input and encoder memory); waits for spec v2 graph wiring.",
    "transformer.MultiHeadAttention": "Needs separate query, key, value and mask inputs; waits for spec v2 graph wiring.",
    "revin.RevIN": "Paired normalize/denormalize calls share state; waits for spec v2 graph wiring.",
    "autoformer.SeriesDecompositionBlock": "Both seasonal and trend outputs are needed; waits for spec v2 graph wiring.",
}

# shortcut: classes not yet triaged; each batch moves entries to the catalog or to EXCLUDED until this is empty.
PENDING = (
    "autoformer.AutoCorrelation",
    "autoformer.AutoformerDecoderLayer",
    "autoformer.AutoformerEncoder",
    "autoformer.AutoformerEncoderLayer",
    "autoformer.MovingAvgBlock",
    "autoformer.SeasonalLayerNorm",
    "brits.BackboneBRITS",
    "brits.BackboneRITS",
    "brits.FeatureRegression",
    "crli.BackboneCRLI",
    "crli.CrliDecoder",
    "crli.CrliDiscriminator",
    "crli.CrliGenerator",
    "crli.MultiRNNCell",
    "crossformer.CrossformerDecoder",
    "crossformer.CrossformerDecoderLayer",
    "crossformer.CrossformerEncoder",
    "crossformer.ScaleBlock",
    "crossformer.SegMerging",
    "crossformer.TwoStageAttentionLayer",
    "csai.BackboneBCSAI",
    "csai.BackboneCSAI",
    "csai.Conv1dWithInit",
    "csai.Decay",
    "csai.Decay_obs",
    "csai.FeatureRegression",
    "csai.PositionalEncoding",
    "csai.TorchTransformerEncoder",
    "csdi.BackboneCSDI",
    "csdi.CsdiDiffusionEmbedding",
    "csdi.CsdiDiffusionModel",
    "csdi.CsdiResidualBlock",
    "dlinear.BackboneDLinear",
    "etsformer.DampingLayer",
    "etsformer.ETSformerDecoder",
    "etsformer.ETSformerDecoderLayer",
    "etsformer.ETSformerEncoder",
    "etsformer.ETSformerEncoderLayer",
    "etsformer.ExponentialSmoothing",
    "etsformer.Feedforward",
    "etsformer.FourierLayer",
    "etsformer.GrowthLayer",
    "etsformer.LevelLayer",
    "fedformer.FEDformerDecoder",
    "fedformer.FEDformerEncoder",
    "fedformer.FourierBlock",
    "fedformer.FourierCrossAttention",
    "fedformer.FourierCrossAttentionW",
    "fedformer.MWT_CZ1d",
    "fedformer.MultiWaveletCross",
    "fedformer.MultiWaveletTransform",
    "fedformer.SeriesDecompositionMultiBlock",
    "fedformer.sparseKernelFT1d",
    "film.BackboneFiLM",
    "film.HiPPO_LegT",
    "film.SpectralConv1d",
    "fits.BackboneFITS",
    "frets.BackboneFreTS",
    "gpt4ts.BackboneGPT4TS",
    "gpvae.BackboneGPVAE",
    "gpvae.CustomConv1d",
    "gpvae.GpvaeDecoder",
    "gpvae.GpvaeEncoder",
    "grud.BackboneGRUD",
    "grud.TemporalDecay",
    "helix.BackboneHELIX",
    "helix.DimensionalAttention",
    "helix.TimeSeriesEmbedding2D",
    "helix.UnifiedAttentionEncoder",
    "imputeformer.AttentionLayer",
    "imputeformer.Dense",
    "imputeformer.EmbeddedAttention",
    "imputeformer.EmbeddedAttentionLayer",
    "imputeformer.MLP",
    "imputeformer.ProjectedAttentionLayer",
    "inception.InceptionBlockV1",
    "inception.InceptionTransBlockV1",
    "informer.ConvLayer",
    "informer.InformerDecoder",
    "informer.InformerDecoderLayer",
    "informer.InformerEncoder",
    "informer.InformerEncoderLayer",
    "informer.ProbAttention",
    "koopa.BackboneKoopa",
    "koopa.FourierFilter",
    "koopa.KPLayer",
    "koopa.KPLayerApprox",
    "koopa.MLP",
    "koopa.TimeInvKP",
    "koopa.TimeVarKP",
    "lifts.InitialNoiseProcessorLearnable",
    "lifts.PositionWiseFeedForward",
    "lifts.ResMLPBlock",
    "lifts.RoPE1D",
    "lifts.RoPEEncoderLayer",
    "lifts.RoPEMultiHeadAttention",
    "lifts.SSM_Decoder_V2",
    "lifts.SSM_Filter",
    "lifts.SSM_Out_Fo_MLP",
    "lifts.SSM_Out_Fx_MLP",
    "lifts.SSM_Smoother",
    "lifts.SSM_Transition_G",
    "lifts.ScaledDotProductAttention",
    "lifts._LIFTSDataParallel",
    "micn.BackboneMICN",
    "micn.MIC",
    "micn.SeasonalPrediction",
    "mixlinear.BackboneMixLinear",
    "moderntcn.BackboneModernTCN",
    "moderntcn.Block",
    "moderntcn.LayerNorm",
    "moderntcn.ReparamLargeKernelConv",
    "moderntcn.Stage",
    "moment.BackboneMOMENT",
    "moment.ClassificationHead",
    "moment.ForecastingHead",
    "moment.PatchEmbedding",
    "moment.Patching",
    "moment.PretrainHead",
    "moment.RevIN",
    "mrnn.BackboneMRNN",
    "mrnn.MrnnFcnRegression",
    "nonstationary_transformer.DeStationaryAttention",
    "nonstationary_transformer.NonstationaryTransformerEncoder",
    "nonstationary_transformer.Projector",
    "patchtst.ClassificationHead",
    "patchtst.FlattenHead",
    "patchtst.RegressionHead",
    "patchtst.SigmoidRange",
    "pyraformer.Bottleneck_Construct",
    "pyraformer.ConvLayer",
    "pyraformer.PyraformerEncoder",
    "raindrop.BackboneRaindrop",
    "raindrop.ObservationPropagation",
    "raindrop.PositionalEncoding",
    "reformer.FullQKAttention",
    "reformer.LSHAttention",
    "reformer.LSHSelfAttention",
    "reformer.LocalAttention",
    "reformer.ReformerEncoder",
    "reformer.ReformerLayer",
    "reformer.SinusoidalEmbeddings",
    "saits.BackboneSAITS",
    "saits.SaitsLoss",
    "scinet.BackboneSCINet",
    "scinet.EncoderTree",
    "scinet.Interactor",
    "scinet.InteractorLevel",
    "scinet.LevelSCINet",
    "scinet.SCINet_Tree",
    "scinet.Splitting",
    "seft.BackboneSeFT",
    "seft._PMA",
    "seft._SAB",
    "segrnn.BackboneSegRNN",
    "stemgnn.BackboneStemGNN",
    "stemgnn.GLU",
    "stemgnn.StockBlockLayer",
    "tcn.BackboneTCN",
    "tcn.Chomp1d",
    "tefn.BackboneTEFN",
    "tefn.EvidenceMachineKernel",
    "tide.LayerNorm",
    "tide.TiDE",
    "tide.TideDecoder",
    "tide.TideEncoder",
    "timellm.BackboneTimeLLM",
    "timellm.ReprogrammingLayer",
    "timemixer.DFT_series_decomp",
    "timemixer.MultiScaleSeasonMixing",
    "timemixer.MultiScaleTrendMixing",
    "timemixer.PastDecomposableMixing",
    "timemixerpp.ColAttention",
    "timemixerpp.MixerBlock",
    "timemixerpp.MultiScaleSeasonCross",
    "timemixerpp.MultiScaleTrendCross",
    "timemixerpp.RowAttention",
    "timesnet.BackboneTimesNet",
    "timesnet.TimesBlock",
    "tkan.BackboneTKAN",
    "tkan.KANLinear",
    "tkan.TKANCell",
    "totem.Decoder",
    "totem.Encoder",
    "totem.Residual",
    "totem.ResidualStack",
    "totem.VQVAE",
    "totem.VectorQuantizer",
    "transformer.AttentionOperator",
    "transformer.DataEmbedding",
    "transformer.FixedEmbedding",
    "transformer.PositionWiseFeedForward",
    "transformer.PositionalEncoding",
    "transformer.ScaledDotProductAttention",
    "transformer.TemporalEmbedding",
    "transformer.TimeFeatureEmbedding",
    "transformer.TokenEmbedding",
    "transformer.TransformerEncoderLayer",
    "trmf.BackboneTRMF",
    "ts2vec.ConvBlock",
    "ts2vec.DilatedConvEncoder",
    "ts2vec.SamePadConv",
    "ts2vec.TS2VecEncoder",
    "tsicl.Attention",
    "tsicl.CrossAttention",
    "tsicl.Encoder",
    "tsicl.FeedForward",
    "tsicl.FourierPositionalEmbedding",
    "tsicl.GEGLU",
    "tsicl.ICLearning",
    "tsicl.ICLearningCrossAttn",
    "tsicl.MLP",
    "tsicl.MultiScaleAttention",
    "tsicl.MultiScaleNeRFEncoding",
    "tsicl.MultiheadAttention",
    "tsicl.MultiheadAttentionBlock",
    "tsicl.NeRFEncoding",
    "tsicl.PerceiverEncoder",
    "tsicl.PreNorm",
    "tsicl.PreNormCross",
    "tsicl.RotaryEmbedding",
    "tsicl.TSICLNetwork",
    "tslanet.Adaptive_Spectral_Block",
    "tslanet.BackboneTSLANet",
    "tslanet.DropPath",
    "tslanet.ICB",
    "tslanet.PatchEmbed",
    "tslanet.TSLANet_layer",
    "usgan.BackboneUSGAN",
    "usgan.UsganDiscriminator",
    "vader.BackboneVaDER",
    "vader.GMMLayer",
    "vader.ImplicitImputation",
    "vader.PeepholeLSTMCell",
)


def module_classes() -> dict[str, str]:
    """Return ``{"package.Class": "package/file.py"}`` for every class defining ``forward()``, without importing."""
    found = {}
    for path in sorted(_MODULES_ROOT.rglob("*.py")):
        relative = path.relative_to(_MODULES_ROOT)
        if path.name == "__init__.py" or len(relative.parts) < 2 or relative.parts[0].endswith("_indev"):
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef) and any(
                isinstance(item, ast.FunctionDef) and item.name == "forward" for item in node.body
            ):
                found[f"{relative.parts[0]}.{node.name}"] = relative.as_posix()
    return found


def _catalogued() -> dict[str, str]:
    result = {}
    for entry in CATALOG:
        module, symbol = entry["target"].split(":")
        parts = module.split(".")
        if parts[:3] == ["pypots", "nn", "modules"]:
            result[f"{parts[3]}.{symbol}"] = entry["name"]
    return result


def coverage() -> dict:
    """Report each module class as catalogued, excluded or pending, plus classes the inventory does not account for."""
    classes, catalogued = module_classes(), _catalogued()
    pending = set(PENDING)
    report = {"catalogued": {}, "excluded": {}, "pending": [], "unaccounted": []}
    for key in classes:
        if key in catalogued:
            report["catalogued"][key] = catalogued[key]
        elif key in EXCLUDED:
            report["excluded"][key] = EXCLUDED[key]
        elif key in pending:
            report["pending"].append(key)
        else:
            report["unaccounted"].append(key)
    report["stale"] = sorted((set(EXCLUDED) | pending | set(catalogued)) - set(classes))
    report["counts"] = {name: len(report[name]) for name in ("catalogued", "excluded", "pending", "unaccounted")}
    report["counts"]["total"] = len(classes)
    return report
