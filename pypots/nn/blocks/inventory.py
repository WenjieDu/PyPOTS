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
    "lifts.InitialNoiseProcessorLearnable": "Other: requires a batch size and device and samples initial noise during evaluation.",
    "lifts.PositionWiseFeedForward": "Internal sublayer of lifts_rope_encoder_layer: pre-normalized residual feed-forward path.",
    "lifts.ResMLPBlock": "Internal sublayer of SSM_Out_Fx_MLP: residual MLP for the stochastic state-space decoders.",
    "lifts.RoPE1D": "Internal sublayer of RoPEMultiHeadAttention: caches rotary factors for its projected heads.",
    "lifts.RoPEMultiHeadAttention": "Needs multiple inputs (spec v2): separate query, key and value sequences.",
    "lifts.SSM_Decoder_V2": "Other: samples decoder noise in evaluation unless supplied per-feature noise on a folded grid.",
    "lifts.SSM_Filter": "Other: draws observation and latent noise internally even in evaluation.",
    "lifts.SSM_Out_Fo_MLP": "Other: draws fresh noise during evaluation unless a latent-aligned noise tensor is supplied.",
    "lifts.SSM_Out_Fx_MLP": "Other: draws fresh noise during evaluation unless a latent-aligned noise tensor is supplied.",
    "lifts.SSM_Smoother": "Other: the recurrent step draws fresh noise during evaluation unless supplied explicitly.",
    "lifts.SSM_Transition_G": "Other: the transition draws fresh noise during evaluation unless supplied explicitly.",
    "lifts.ScaledDotProductAttention": "Needs multiple inputs (spec v2): separate projected query, key and value heads.",
    "lifts._LIFTSDataParallel": "Other: wraps an existing module for device replication and accepts its input dictionary.",
    "micn.MIC": "Internal sublayer of micn_backbone: processes one set of configured convolution scales.",
    "micn.SeasonalPrediction": "Internal sublayer of micn_backbone: runs the MIC layers and output projection.",
    "moderntcn.Block": "Internal sublayer of moderntcn_stage: one residual block on the patch grid.",
    "moderntcn.LayerNorm": "Internal sublayer of ModernTCN: reshapes patch grids around ordinary layer normalization.",
    "moderntcn.ReparamLargeKernelConv": "Internal sublayer of moderntcn_stage: depthwise temporal convolution and its auxiliary training kernel.",
    "moment.BackboneMOMENT": "Pretrained or external dependency: supported T5 backbones load Hugging Face config or weights.",
    "moment.ClassificationHead": "Task-specific head: reduces channel patch encodings to class logits.",
    "moment.PatchEmbedding": "Needs multiple inputs (spec v2): both the patch grid and a shared timestep mask.",
    "moment.RevIN": "Other: stores normalization statistics on the instance; the shared RevIN has explicit catalog stages.",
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
    "raindrop.BackboneRaindrop": "Pretrained or external dependency: graph propagation requires torch_geometric, torch_scatter and torch_sparse.",
    "raindrop.ObservationPropagation": "Pretrained or external dependency: uses torch_geometric message passing and torch_scatter aggregation.",
    "raindrop.PositionalEncoding": "Pretrained or external dependency: its module imports Raindrop graph operators requiring optional PyG packages.",
    "reformer.FullQKAttention": "Needs multiple inputs (spec v2): shared query/key tensor and a separate value tensor.",
    "reformer.LSHAttention": "Needs multiple inputs (spec v2): shared query/key tensor and a separate value tensor.",
    "reformer.LSHSelfAttention": "Other: LSH draws new random rotations during evaluation.",
    "reformer.LocalAttention": "Needs multiple inputs (spec v2): projected queries, keys and values.",
    "reformer.ReformerEncoder": "Other: its LSH layers draw new random rotations during evaluation.",
    "reformer.ReformerLayer": "Other: its LSH attention draws new random rotations during evaluation.",
    "reformer.SinusoidalEmbeddings": "Internal sublayer of LocalAttention: produces position frequencies and optional scales.",
    "revin.RevIN": "Other: its paired norm/denorm calls share hidden state; use revin_norm and revin_denorm, which wrap it.",
    "saits.SaitsLoss": "Training-specific: computes reconstruction and imputation losses with separate masks.",
    "scinet.Interactor": "Multiple outputs needed (spec v2): both updated even and odd streams.",
    "scinet.InteractorLevel": "Internal sublayer of scinet_encoder_tree: forwards both parity streams to one tree level.",
    "scinet.LevelSCINet": "Internal sublayer of scinet_encoder_tree: reorders the two parity streams for recursion.",
    "scinet.SCINet_Tree": "Internal sublayer of scinet_encoder_tree: recursive node implementation.",
    "scinet.Splitting": "Multiple outputs needed (spec v2): both even and odd subsequences.",
    "seft.BackboneSeFT": "Task-specific head: pools observation tokens to class logits.",
    "stemgnn.StockBlockLayer": "Needs multiple inputs (spec v2): graph signal and graph Laplacian polynomials.",
    "tcn.Chomp1d": "Internal sublayer of tcn_temporal_block: removes right padding after a causal convolution.",
    "tefn.EvidenceMachineKernel": "Internal sublayer of tefn_backbone: returns unsummed per-source evidence.",
    "tide.LayerNorm": "Internal sublayer of tide_residual_block: ordinary layer normalization with a bias switch.",
    "tide.TiDE": "Needs multiple inputs (spec v2): history values and dynamic covariates.",
    "timellm.BackboneTimeLLM": "Pretrained or external dependency: loads the selected language model and tokenizer from Hugging Face.",
    "timellm.ReprogrammingLayer": "Needs multiple inputs (spec v2): target tokens and a shared source key/value embedding table.",
    "timemixer.DFT_series_decomp": "Multiple outputs needed (spec v2): both the seasonal and trend series.",
    "timemixer.MultiScaleSeasonMixing": "Needs multiple inputs (spec v2): separate seasonal tensors for two or more scales.",
    "timemixer.MultiScaleTrendMixing": "Needs multiple inputs (spec v2): separate trend tensors for two or more scales.",
    "timemixer.PastDecomposableMixing": "Needs multiple inputs (spec v2): a list of history tensors at different scales.",
    "timemixerpp.ColAttention": "Internal sublayer of MixerBlock: attends over one axis of a period image.",
    "timemixerpp.MixerBlock": "Needs multiple inputs (spec v2): a list of history tensors at different scales.",
    "timemixerpp.MultiScaleSeasonCross": "Needs multiple inputs (spec v2): period images for all seasonal scales.",
    "timemixerpp.MultiScaleTrendCross": "Needs multiple inputs (spec v2): period images for all trend scales.",
    "timemixerpp.RowAttention": "Internal sublayer of MixerBlock: attends over one axis of a period image.",
    "tkan.TKANCell": "Internal sublayer of tkan_backbone: one recurrent step with hidden, cell and list-valued sub-layer states.",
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
    "transformer.TransformerDecoderLayer": "Other: its constructor takes attention-operator objects; use transformer_decoder with n_layers=1.",
    "trmf.BackboneTRMF": "Stateful or paired calls (spec v2): fits NumPy factors in forward and returns imputations from a later method.",
    "ts2vec.ConvBlock": "Internal sublayer of ts2vec_dilated_conv_encoder: one residual unit in the dilation stack.",
    "ts2vec.SamePadConv": "Internal sublayer of ts2vec_dilated_conv_encoder: trims one extra position for even receptive fields.",
    "tsicl.CrossAttention": "Needs multiple inputs (spec v2): separate query, key and value sequences.",
    "tsicl.FeedForward": "Internal sublayer of PerceiverEncoder: pointwise residual feed-forward branch.",
    "tsicl.GEGLU": "Internal sublayer of PerceiverEncoder: split-and-gate activation in its feed-forward branch.",
    "tsicl.ICLearning": "Needs multiple inputs (spec v2): localized row embeddings and aligned context target values.",
    "tsicl.ICLearningCrossAttn": "Needs multiple inputs (spec v2): localized row embeddings and aligned context targets and optional covariates.",
    "tsicl.MLP": "Internal sublayer of ICLearningCrossAttn: pointwise MLP with a sequence of hidden widths.",
    "tsicl.MultiScaleAttention": "Needs multiple inputs (spec v2): rank-four query grid and rank-three key/value context.",
    "tsicl.MultiScaleNeRFEncoding": "Internal sublayer of PerceiverEncoder: stacks coordinate encodings at configured frequency bands.",
    "tsicl.MultiheadAttention": "Needs multiple inputs (spec v2): separate queries, keys and values for attention.",
    "tsicl.MultiheadAttentionBlock": "Internal sublayer of tsicl_encoder: attention block using the encoder's rotary embedding.",
    "tsicl.NeRFEncoding": "Internal sublayer of tsicl_fourier_embedding: deterministic sinusoidal coordinate features.",
    "tsicl.PerceiverEncoder": "Needs multiple inputs (spec v2): needs numeric coordinates paired with each target/context series.",
    "tsicl.PreNorm": "Internal sublayer of PerceiverEncoder: wraps an injected attention or feed-forward module.",
    "tsicl.PreNormCross": "Internal sublayer of PerceiverEncoder: normalizes inputs to an injected cross-attention module.",
    "tsicl.RotaryEmbedding": "Internal sublayer of tsicl_encoder: generates rotary phases from token positions.",
    "tsicl.TSICLNetwork": "Other: its constructor takes configured Perceiver encoder and in-context head modules.",
    "tslanet.Adaptive_Spectral_Block": "Internal sublayer of tslanet_layer: selects shared high-frequency components before convolution.",
    "tslanet.DropPath": "Internal sublayer of tslanet_layer: training-time stochastic depth.",
    "tslanet.ICB": "Internal sublayer of tslanet_layer: convolves and gates the filtered embeddings.",
    "usgan.BackboneUSGAN": "Training-specific: alternates generator and discriminator objectives and changes its return tuple in training.",
    "usgan.UsganDiscriminator": "Training-specific: adversarial critic samples hint masks for missing-value discrimination.",
    "vader.BackboneVaDER": "Training-specific: samples a variational latent and returns mixture and posterior terms for clustering.",
    "vader.GMMLayer": "Training-specific: exposes mixture parameters initialized from a fitted GMM by a separate call.",
    "vader.ImplicitImputation": "Other: multiplies the projected values by 1 - X, so it can change observed values.",
    "vader.PeepholeLSTMCell": "Internal sublayer of BackboneVaDER: one recurrent step returning paired hidden and cell state.",
}

PENDING = ()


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
