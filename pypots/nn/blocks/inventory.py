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
    "autoformer.AutoCorrelation": "Needs multiple inputs (spec v2): projected queries, keys and values.",
    "autoformer.AutoformerDecoderLayer": "Needs multiple inputs (spec v2): decoder states and encoder memory.",
    "autoformer.AutoformerEncoderLayer": "Internal sublayer of autoformer_encoder: requires a configured correlation operator.",
    "autoformer.SeasonalLayerNorm": "Internal sublayer of autoformer_encoder: channel normalization followed by temporal centering.",
    "autoformer.SeriesDecompositionBlock": "Multiple outputs needed (spec v2): both the seasonal residual and the trend.",
    "brits.BackboneBRITS": "Needs multiple inputs (spec v2): values, masks and time deltas in both directions.",
    "brits.BackboneRITS": "Needs multiple inputs (spec v2): values, missingness and time deltas for one direction.",
    "crli.BackboneCRLI": "Training-specific: jointly returns adversarial predictions, reconstructions and clustering embeddings.",
    "crli.CrliDecoder": "Task-specific head: decodes generator states into reconstructions and the clustering latent.",
    "crli.CrliDiscriminator": "Training-specific: discriminator for adversarial imputation training.",
    "crli.CrliGenerator": "Training-specific: produces both the adversarial imputation latent and decoder states.",
    "crli.MultiRNNCell": "Internal sublayer of CrliGenerator: evolves directional recurrent states with an observation mask.",
    "crossformer.CrossformerDecoder": "Needs multiple inputs (spec v2): decoder states and encoder outputs for every scale.",
    "crossformer.CrossformerDecoderLayer": "Needs multiple inputs (spec v2): decoder states and cross-attention memory.",
    "crossformer.ScaleBlock": "Internal sublayer of crossformer_encoder: runs attention at one selected scale.",
    "crossformer.SegMerging": "Internal sublayer of crossformer_encoder: groups segment embeddings between scales.",
    "csai.BackboneBCSAI": "Needs multiple inputs (spec v2): both directions' values, masks, deltas, last observations and intervals.",
    "csai.BackboneCSAI": "Needs multiple inputs (spec v2): values, masks, deltas, last observations and intervals.",
    "csai.Conv1dWithInit": "Internal sublayer of BackboneCSAI: standard convolution with Kaiming weight initialization.",
    "csai.Decay": "Internal sublayer of BackboneCSAI: maps elapsed time to recurrent decay gates.",
    "csai.Decay_obs": "Internal sublayer of BackboneCSAI: weights observation gaps relative to median intervals.",
    "csai.FeatureRegression": "Internal sublayer of BackboneCSAI: masked linear regression also available as brits_feature_regression.",
    "csai.PositionalEncoding": "Internal sublayer of BackboneCSAI: sequence-first sinusoidal positional encoding.",
    "csai.TorchTransformerEncoder": "Internal sublayer of BackboneCSAI: stock sequence-first PyTorch encoder.",
    "csdi.BackboneCSDI": "Training-specific: samples a stochastic reverse diffusion process conditioned on observations and side information.",
    "csdi.CsdiDiffusionEmbedding": "Training-specific: embeds discrete diffusion step indices.",
    "csdi.CsdiDiffusionModel": "Training-specific: denoising prediction requires noisy targets, conditioning and diffusion steps.",
    "csdi.CsdiResidualBlock": "Training-specific: diffusion hidden state, conditioning and step embedding produce residual and skip outputs.",
    "dlinear.BackboneDLinear": "Needs multiple inputs (spec v2): separate seasonal and trend series, also returned separately.",
    "etsformer.ETSformerDecoder": "Needs multiple inputs (spec v2): growth and season lists from the encoder.",
    "etsformer.ETSformerDecoderLayer": "Needs multiple inputs (spec v2): separate growth and seasonal tensors.",
    "etsformer.ETSformerEncoder": "Needs multiple inputs (spec v2): both the residual embeddings and raw level series.",
    "etsformer.ETSformerEncoderLayer": "Needs multiple inputs (spec v2): updates residual and level streams jointly.",
    "etsformer.ExponentialSmoothing": "Internal sublayer of etsformer_growth: smooths projected per-head growth differences.",
    "etsformer.Feedforward": "Internal sublayer of ETSformerEncoderLayer: width-preserving pointwise feed-forward path.",
    "etsformer.LevelLayer": "Needs multiple inputs (spec v2): level, growth and seasonal state.",
    "fedformer.FEDformerDecoder": "Needs multiple inputs (spec v2): the wrapped decoder needs memory and an initial trend alongside decoder states.",
    "fedformer.FourierBlock": "Internal sublayer of fedformer_encoder: Fourier transform of projected attention heads.",
    "fedformer.FourierCrossAttention": "Needs multiple inputs (spec v2): distinct projected queries and keys.",
    "fedformer.FourierCrossAttentionW": "Needs multiple inputs (spec v2): distinct projected queries and keys.",
    "fedformer.MWT_CZ1d": "Internal sublayer of MultiWaveletTransform: decomposes internal wavelet coefficient tensors.",
    "fedformer.MultiWaveletCross": "Needs multiple inputs (spec v2): separate projected queries, keys and values.",
    "fedformer.MultiWaveletTransform": "Needs multiple inputs (spec v2): projected value tensor and a query that supplies its target length.",
    "fedformer.SeriesDecompositionMultiBlock": "Multiple outputs needed (spec v2): both the seasonal residual and the learned trend.",
    "fedformer.sparseKernelFT1d": "Internal sublayer of MWT_CZ1d: spectral multiplication of wavelet coefficients.",
    "film.HiPPO_LegT": "Internal sublayer of film_backbone: produces a time-major grid of Legendre coefficients.",
    "film.SpectralConv1d": "Internal sublayer of film_backbone: filters Legendre coefficient grids across time.",
    "gpt4ts.BackboneGPT4TS": "Pretrained or external dependency: constructs pretrained GPT-2 with Transformers.",
    "gpvae.BackboneGPVAE": "Training-specific: samples a latent distribution and returns the variational loss.",
    "gpvae.CustomConv1d": "Internal sublayer of GpvaeEncoder: adapts convolution axis order and trims even-kernel padding.",
    "gpvae.GpvaeDecoder": "Training-specific: constructs a likelihood distribution from the sampled latent.",
    "gpvae.GpvaeEncoder": "Training-specific: constructs a Gaussian posterior with mean and temporal covariance.",
    "grud.BackboneGRUD": "Needs multiple inputs (spec v2): values, masks, time deltas, empirical means and forward-filled values.",
    "helix.UnifiedAttentionEncoder": "Internal sublayer of helix_feature_attention: width-preserving self-attention and feed-forward path.",
    "imputeformer.AttentionLayer": "Needs multiple inputs (spec v2): separate query, key and value tensors.",
    "imputeformer.Dense": "Internal sublayer of imputeformer_mlp: ReLU hidden projection.",
    "imputeformer.EmbeddedAttention": "Needs multiple inputs (spec v2): values and separately supplied node embeddings.",
    "imputeformer.EmbeddedAttentionLayer": "Needs multiple inputs (spec v2): the input tensor and its node embeddings.",
    "inception.InceptionTransBlockV1": "Needs multiple inputs (spec v2): the data grid and a target grid size from another scale.",
    "informer.InformerDecoder": "Needs multiple inputs (spec v2): decoder states, encoder memory and an initial trend.",
    "informer.InformerDecoderLayer": "Needs multiple inputs (spec v2): decoder states and encoder memory.",
    "informer.InformerEncoderLayer": "Internal sublayer of informer_encoder: requires a configured attention module.",
    "informer.ProbAttention": "Needs multiple inputs (spec v2): projected queries, keys and values.",
    "koopa.BackboneKoopa": "Stateful or paired calls (spec v2): fits a frequency mask on a training data loader before forward.",
    "koopa.FourierFilter": "Multiple outputs needed (spec v2): both the time-variant and time-invariant series.",
    "koopa.KPLayer": "Multiple outputs needed (spec v2): reconstructs snapshots and predicts future snapshots.",
    "koopa.KPLayerApprox": "Multiple outputs needed (spec v2): reconstructs snapshots and forecasts them with a fitted transition.",
    "koopa.TimeVarKP": "Multiple outputs needed (spec v2): backcast updates the residual and forecast contributes to the prediction.",
    "micn.MIC": "Internal sublayer of micn_backbone: processes one set of configured convolution scales.",
    "micn.SeasonalPrediction": "Internal sublayer of micn_backbone: runs the MIC layers and output projection.",
    "moderntcn.Block": "Internal sublayer of moderntcn_stage: one residual block on the patch grid.",
    "moderntcn.LayerNorm": "Internal sublayer of ModernTCN: reshapes patch grids around ordinary layer normalization.",
    "moderntcn.ReparamLargeKernelConv": "Internal sublayer of moderntcn_stage: depthwise temporal convolution and its auxiliary training kernel.",
    "mrnn.BackboneMRNN": "Needs multiple inputs (spec v2): directional values, masks and time deltas.",
    "mrnn.MrnnFcnRegression": "Needs multiple inputs (spec v2): raw values, mask and recurrent imputation.",
    "nonstationary_transformer.DeStationaryAttention": "Needs multiple inputs (spec v2): queries, keys, values and de-stationary factors.",
    "nonstationary_transformer.NonstationaryTransformerEncoder": "Needs multiple inputs (spec v2): requires tau and delta from the input-statistics projectors.",
    "nonstationary_transformer.Projector": "Needs multiple inputs (spec v2): original series and its statistics.",
    "patchtst.ClassificationHead": "Task-specific head: selects the final patch for classification logits.",
    "patchtst.RegressionHead": "Task-specific head: maps final patch embeddings to per-sample regression outputs.",
    "patchtst.SigmoidRange": "Internal sublayer of RegressionHead: rescales the sigmoid to target bounds.",
    "pyraformer.Bottleneck_Construct": "Internal sublayer of pyraformer_encoder: creates the pyramid used by its attention mask.",
    "pyraformer.ConvLayer": "Internal sublayer of pyraformer_encoder: downsamples one pyramid level.",
    "reformer.FullQKAttention": "Needs multiple inputs (spec v2): shared query/key tensor and a separate value tensor.",
    "reformer.LSHAttention": "Needs multiple inputs (spec v2): shared query/key tensor and a separate value tensor.",
    "reformer.LSHSelfAttention": "Other: LSH draws new random rotations during evaluation.",
    "reformer.LocalAttention": "Needs multiple inputs (spec v2): projected queries, keys and values.",
    "reformer.ReformerEncoder": "Other: its LSH layers draw new random rotations during evaluation.",
    "reformer.ReformerLayer": "Other: its LSH attention draws new random rotations during evaluation.",
    "reformer.SinusoidalEmbeddings": "Internal sublayer of LocalAttention: produces position frequencies and optional scales.",
    "revin.RevIN": "Stateful or paired calls (spec v2): normalization stores statistics for denormalization.",
    "saits.SaitsLoss": "Training-specific: computes reconstruction and imputation losses with separate masks.",
    "scinet.Interactor": "Multiple outputs needed (spec v2): both updated even and odd streams.",
    "scinet.InteractorLevel": "Internal sublayer of scinet_encoder_tree: forwards both parity streams to one tree level.",
    "scinet.LevelSCINet": "Internal sublayer of scinet_encoder_tree: reorders the two parity streams for recursion.",
    "scinet.SCINet_Tree": "Internal sublayer of scinet_encoder_tree: recursive node implementation.",
    "scinet.Splitting": "Multiple outputs needed (spec v2): both even and odd subsequences.",
    "stemgnn.StockBlockLayer": "Needs multiple inputs (spec v2): graph signal and graph Laplacian polynomials.",
    "tcn.Chomp1d": "Internal sublayer of tcn_temporal_block: removes right padding after a causal convolution.",
    "tefn.EvidenceMachineKernel": "Internal sublayer of tefn_backbone: returns unsummed per-source evidence.",
    "tide.LayerNorm": "Internal sublayer of tide_residual_block: ordinary layer normalization with a bias switch.",
    "tide.TiDE": "Needs multiple inputs (spec v2): history values and dynamic covariates.",
    "timemixer.DFT_series_decomp": "Multiple outputs needed (spec v2): both the seasonal and trend series.",
    "timemixer.MultiScaleSeasonMixing": "Needs multiple inputs (spec v2): separate seasonal tensors for two or more scales.",
    "timemixer.MultiScaleTrendMixing": "Needs multiple inputs (spec v2): separate trend tensors for two or more scales.",
    "timemixer.PastDecomposableMixing": "Needs multiple inputs (spec v2): a list of history tensors at different scales.",
    "timemixerpp.ColAttention": "Internal sublayer of MixerBlock: attends over one axis of a period image.",
    "timemixerpp.MixerBlock": "Needs multiple inputs (spec v2): a list of history tensors at different scales.",
    "timemixerpp.MultiScaleSeasonCross": "Needs multiple inputs (spec v2): period images for all seasonal scales.",
    "timemixerpp.MultiScaleTrendCross": "Needs multiple inputs (spec v2): period images for all trend scales.",
    "timemixerpp.RowAttention": "Internal sublayer of MixerBlock: attends over one axis of a period image.",
    "totem.Decoder": "Training-specific: reconstructs a series from the VQ tokenizer latent and configured compression factor.",
    "totem.Encoder": "Training-specific: compresses one channel into pre-quantization tokenizer latents.",
    "totem.Residual": "Internal sublayer of VQVAE: residual convolution used by the tokenizer.",
    "totem.ResidualStack": "Internal sublayer of VQVAE: shared convolution stack for tokenization and reconstruction.",
    "totem.VQVAE": "Training-specific: tokenizer training requires reconstruction and quantization losses plus codebook outputs.",
    "totem.VectorQuantizer": "Training-specific: returns straight-through quantization, commitment loss and codebook information.",
    "transformer.AttentionOperator": "Other: abstract attention interface without a forward implementation.",
    "transformer.FixedEmbedding": "Internal sublayer of transformer_data_embedding: fixed lookup table for calendar fields.",
    "transformer.MultiHeadAttention": "Needs multiple inputs (spec v2): projected queries, keys and values.",
    "transformer.PositionWiseFeedForward": "Internal sublayer of transformer_encoder_layer: residual feed-forward path.",
    "transformer.PositionalEncoding": "Internal sublayer of transformer_data_embedding: deterministic position table.",
    "transformer.ScaledDotProductAttention": "Needs multiple inputs (spec v2): projected queries, keys and values.",
    "transformer.TemporalEmbedding": "Other: consumes integer calendar fields with a different value contract from series embeddings.",
    "transformer.TimeFeatureEmbedding": "Internal sublayer of transformer_data_embedding: linear projection of calendar features.",
    "transformer.TokenEmbedding": "Internal sublayer of transformer_data_embedding: circular convolution of source values.",
    "transformer.TransformerDecoder": "Needs multiple inputs (spec v2): decoder states and encoder memory.",
    "transformer.TransformerDecoderLayer": "Needs multiple inputs (spec v2): decoder states and encoder memory.",
    "tslanet.Adaptive_Spectral_Block": "Internal sublayer of tslanet_layer: selects shared high-frequency components before convolution.",
    "tslanet.DropPath": "Internal sublayer of tslanet_layer: training-time stochastic depth.",
    "tslanet.ICB": "Internal sublayer of tslanet_layer: convolves and gates the filtered embeddings.",
}

# shortcut: classes not yet triaged; each batch moves entries to the catalog or to EXCLUDED until this is empty.
PENDING = (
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
    "moment.BackboneMOMENT",
    "moment.ClassificationHead",
    "moment.ForecastingHead",
    "moment.PatchEmbedding",
    "moment.Patching",
    "moment.PretrainHead",
    "moment.RevIN",
    "raindrop.BackboneRaindrop",
    "raindrop.ObservationPropagation",
    "raindrop.PositionalEncoding",
    "seft.BackboneSeFT",
    "seft._PMA",
    "seft._SAB",
    "timellm.BackboneTimeLLM",
    "timellm.ReprogrammingLayer",
    "tkan.BackboneTKAN",
    "tkan.KANLinear",
    "tkan.TKANCell",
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
