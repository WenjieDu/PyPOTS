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
    "autoformer.AutoformerDecoderLayer": "Other: the constructor requires configured self- and cross-correlation operator modules.",
    "autoformer.AutoformerEncoderLayer": "Internal sublayer of autoformer_encoder: requires a configured correlation operator.",
    "autoformer.DecompositionEncoder": "Internal part of autoformer_encoder and fedformer_encoder: takes configured decomposition layers.",
    "autoformer.SeasonalLayerNorm": "Internal sublayer of autoformer_encoder: channel normalization followed by temporal centering.",
    "brits.BackboneRITS": "Other: one direction of BRITS; brits_backbone runs both directions.",
    "crli.BackboneCRLI": "Training-specific: jointly returns adversarial predictions, reconstructions and clustering embeddings.",
    "crli.CrliDecoder": "Task-specific head: decodes generator states into reconstructions and the clustering latent.",
    "crli.CrliDiscriminator": "Training-specific: discriminator for adversarial imputation training.",
    "crli.CrliGenerator": "Training-specific: produces both the adversarial imputation latent and decoder states.",
    "crli.MultiRNNCell": "Internal sublayer of CrliGenerator: evolves directional recurrent states with an observation mask.",
    "crossformer.CrossformerDecoder": "Other: the constructor needs decoder modules and forward consumes an encoder-output list indexed by scale.",
    "crossformer.CrossformerDecoderLayer": "Other: the constructor needs configured two-stage self-attention and cross-attention modules.",
    "crossformer.ScaleBlock": "Internal sublayer of crossformer_encoder: runs attention at one selected scale.",
    "crossformer.SegMerging": "Internal sublayer of crossformer_encoder: groups segment embeddings between scales.",
    "csai.BackboneBCSAI": "Other: task inputs lack directional time deltas, last observations and observation intervals for its dictionary.",
    "csai.BackboneCSAI": "Other: task inputs lack time deltas, last observations and median observation intervals.",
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
    "etsformer.ETSformerDecoder": "Other: requires a list of decoder layer modules and two lists of tensors indexed by encoder layer.",
    "etsformer.ETSformerEncoder": "Other: requires encoder layer modules and returns variable-length lists of growth and season tensors.",
    "etsformer.ExponentialSmoothing": "Internal sublayer of etsformer_growth: smooths projected per-head growth differences.",
    "etsformer.Feedforward": "Internal sublayer of ETSformerEncoderLayer: width-preserving pointwise feed-forward path.",
    "fedformer.FEDformerDecoder": "Other: its Fourier attention fixes 8 heads and its sequence lengths at construction, and it needs an initial trend input.",
    "fedformer.FourierBlock": "Internal sublayer of fedformer_encoder: Fourier transform of projected attention heads.",
    "fedformer.MWT_CZ1d": "Internal sublayer of MultiWaveletTransform: decomposes internal wavelet coefficient tensors.",
    "fedformer.sparseKernelFT1d": "Internal sublayer of MWT_CZ1d: spectral multiplication of wavelet coefficients.",
    "film.HiPPO_LegT": "Internal sublayer of film_backbone: produces a time-major grid of Legendre coefficients.",
    "film.SpectralConv1d": "Internal sublayer of film_backbone: filters Legendre coefficient grids across time.",
    "gpt4ts.BackboneGPT4TS": "Pretrained or external dependency: constructs pretrained GPT-2 with Transformers.",
    "gpvae.BackboneGPVAE": "Training-specific: samples a latent distribution and returns the variational loss.",
    "gpvae.CustomConv1d": "Internal sublayer of GpvaeEncoder: adapts convolution axis order and trims even-kernel padding.",
    "gpvae.GpvaeDecoder": "Training-specific: constructs a likelihood distribution from the sampled latent.",
    "gpvae.GpvaeEncoder": "Training-specific: constructs a Gaussian posterior with mean and temporal covariance.",
    "grud.BackboneGRUD": "Other: task inputs lack time deltas, per-feature empirical means and forward-filled values.",
    "helix.UnifiedAttentionEncoder": "Internal sublayer of helix_feature_attention: width-preserving self-attention and feed-forward path.",
    "imputeformer.Dense": "Internal sublayer of imputeformer_mlp: ReLU hidden projection.",
    "imputeformer.EmbeddedAttention": "Other: requires a rank-four value grid and unbatched rank-three node embeddings in different layouts.",
    "imputeformer.EmbeddedAttentionLayer": "Other: requires the unbatched learned node-embedding table from the parent backbone.",
    "inception.InceptionTransBlockV1": "Internal sublayer of MultiScaleTrendCross: takes another grid's size as integers, not a tensor input.",
    "informer.InformerDecoder": "Other: its constructor takes decoder layer modules, and forward expects each layer to return states and a trend update.",
    "informer.InformerDecoderLayer": "Other: the constructor takes configured self- and cross-attention modules.",
    "informer.InformerEncoderLayer": "Internal sublayer of informer_encoder: requires a configured attention module.",
    "koopa.BackboneKoopa": "Training-specific: a separate fitting pass over the training data loader selects the shared frequency mask.",
    "koopa.TimeVarKP": "Other: its constructor takes fitted or configured encoder and decoder module objects.",
    "lifts.InitialNoiseProcessorLearnable": "Other: requires a batch size and device and samples initial noise during evaluation.",
    "lifts.PositionWiseFeedForward": "Internal sublayer of lifts_rope_encoder_layer: pre-normalized residual feed-forward path.",
    "lifts.ResMLPBlock": "Internal sublayer of SSM_Out_Fx_MLP: residual MLP for the stochastic state-space decoders.",
    "lifts.RoPE1D": "Internal sublayer of RoPEMultiHeadAttention: caches rotary factors for its projected heads.",
    "lifts.SSM_Decoder_V2": "Other: samples decoder noise in evaluation unless supplied per-feature noise on a folded grid.",
    "lifts.SSM_Filter": "Other: draws observation and latent noise internally even in evaluation.",
    "lifts.SSM_Out_Fo_MLP": "Other: draws fresh noise during evaluation unless a latent-aligned noise tensor is supplied.",
    "lifts.SSM_Out_Fx_MLP": "Other: draws fresh noise during evaluation unless a latent-aligned noise tensor is supplied.",
    "lifts.SSM_Smoother": "Other: the recurrent step draws fresh noise during evaluation unless supplied explicitly.",
    "lifts.SSM_Transition_G": "Other: the transition draws fresh noise during evaluation unless supplied explicitly.",
    "lifts._LIFTSDataParallel": "Other: wraps an existing module for device replication and accepts its input dictionary.",
    "micn.MIC": "Internal sublayer of micn_backbone: processes one set of configured convolution scales.",
    "micn.MultiScaleDecomposition": "Other: series_decomposition averaged over several windows, without learned weights.",
    "micn.SeasonalPrediction": "Internal sublayer of micn_backbone: runs the MIC layers and output projection.",
    "moderntcn.Block": "Internal sublayer of moderntcn_stage: one residual block on the patch grid.",
    "moderntcn.LayerNorm": "Internal sublayer of ModernTCN: reshapes patch grids around ordinary layer normalization.",
    "moderntcn.ReparamLargeKernelConv": "Internal sublayer of moderntcn_stage: depthwise temporal convolution and its auxiliary training kernel.",
    "moment.BackboneMOMENT": "Pretrained or external dependency: supported T5 backbones load Hugging Face config or weights.",
    "moment.CheckpointMOMENT": "Pretrained or external dependency: loads a full MOMENT-1 checkpoint from Hugging Face and fixes its own context, patching and encoder.",
    "moment.ClassificationHead": "Task-specific head: reduces channel patch encodings to class logits.",
    "moment.PatchEmbedding": "Other: requires pooling the feature-level task mask into a shared rank-two timestep mask and wiring it beside rank-four patches.",
    "moment.RevIN": "Other: stores normalization statistics on the instance; the shared RevIN has explicit catalog stages.",
    "mrnn.BackboneMRNN": "Other: task inputs lack forward and backward time deltas, and the backbone expects a directional input dictionary.",
    "nonstationary_transformer.DeStationaryAttention": "Other: requires tau and delta as keyword tensors alongside rank-four positional inputs.",
    "nonstationary_transformer.NonstationaryTransformerEncoder": "Other: requires tau and delta as rank-two keyword tensors alongside the rank-three series.",
    "patchtst.ClassificationHead": "Task-specific head: selects the final patch for classification logits.",
    "patchtst.RegressionHead": "Task-specific head: maps final patch embeddings to per-sample regression outputs.",
    "patchtst.SigmoidRange": "Internal sublayer of RegressionHead: rescales the sigmoid to target bounds.",
    "pyraformer.Bottleneck_Construct": "Internal sublayer of pyraformer_encoder: creates the pyramid used by its attention mask.",
    "pyraformer.ConvLayer": "Internal sublayer of pyraformer_encoder: downsamples one pyramid level.",
    "raindrop.BackboneRaindrop": "Pretrained or external dependency: graph propagation requires torch_geometric, torch_scatter and torch_sparse.",
    "raindrop.ObservationPropagation": "Pretrained or external dependency: uses torch_geometric message passing and torch_scatter aggregation.",
    "raindrop.PositionalEncoding": "Pretrained or external dependency: its module imports Raindrop graph operators requiring optional PyG packages.",
    "reformer.LSHAttention": "Other: hashes queries with fresh random rotations even in evaluation.",
    "reformer.LSHSelfAttention": "Other: LSH draws new random rotations during evaluation.",
    "reformer.ReformerEncoder": "Other: its LSH layers draw new random rotations during evaluation.",
    "reformer.ReformerLayer": "Other: its LSH attention draws new random rotations during evaluation.",
    "reformer.SinusoidalEmbeddings": "Internal sublayer of LocalAttention: produces position frequencies and optional scales.",
    "revin.RevIN": "Other: its paired norm/denorm calls share hidden state; use revin_norm and revin_denorm, which wrap it.",
    "saits.SaitsLoss": "Training-specific: computes reconstruction and imputation losses with separate masks.",
    "scinet.InteractorLevel": "Internal sublayer of scinet_encoder_tree: forwards both parity streams to one tree level.",
    "scinet.LevelSCINet": "Internal sublayer of scinet_encoder_tree: reorders the two parity streams for recursion.",
    "scinet.SCINet_Tree": "Internal sublayer of scinet_encoder_tree: recursive node implementation.",
    "seft.BackboneSeFT": "Task-specific head: pools observation tokens to class logits.",
    "stemgnn.StockBlockLayer": "Other: needs unbatched Laplacian polynomials built across the batch alongside a batched signal grid.",
    "tcn.Chomp1d": "Internal sublayer of tcn_temporal_block: removes right padding after a causal convolution.",
    "tefn.EvidenceMachineKernel": "Internal sublayer of tefn_backbone: returns unsummed per-source evidence.",
    "tide.LayerNorm": "Internal sublayer of tide_residual_block: ordinary layer normalization with a bias switch.",
    "timellm.BackboneTimeLLM": "Pretrained or external dependency: loads the selected language model and tokenizer from Hugging Face.",
    "timellm.ReprogrammingLayer": "Other: uses unbatched source key/value tables obtained from a pretrained model's token embeddings.",
    "timemixer.DFT_series_decomp": "Other: transforms the last axis, zeros sample 0 in the frequency scores and sets a cutoff across the full batch.",
    "timemixer.MultiScaleSeasonMixing": "Other: forward takes a length-dependent list of season tensors and returns a list of scales.",
    "timemixer.MultiScaleTrendMixing": "Other: forward takes a length-dependent list of trend tensors and returns a list of scales.",
    "timemixer.PastDecomposableMixing": "Other: forward consumes and returns lists with one tensor per configured scale.",
    "timemixerpp.ColAttention": "Internal sublayer of MixerBlock: attends over one axis of a period image.",
    "timemixerpp.MixerBlock": "Other: forward consumes and returns scale lists and computes data-dependent period-image shapes internally.",
    "timemixerpp.MultiScaleSeasonCross": "Other: forward consumes a list of period images and returns a list of flattened scales.",
    "timemixerpp.MultiScaleTrendCross": "Other: forward consumes a list of period images and derives each transposed convolution size from the next scale.",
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
    "transformer.PositionWiseFeedForward": "Internal sublayer of transformer_encoder_layer: residual feed-forward path.",
    "transformer.PositionalEncoding": "Internal sublayer of transformer_data_embedding: deterministic position table.",
    "transformer.TemporalEmbedding": "Other: consumes integer calendar fields with a different value contract from series embeddings.",
    "transformer.TimeFeatureEmbedding": "Internal sublayer of transformer_data_embedding: linear projection of calendar features.",
    "transformer.TokenEmbedding": "Internal sublayer of transformer_data_embedding: circular convolution of source values.",
    "transformer.TransformerDecoderLayer": "Other: its constructor takes attention-operator objects; use transformer_decoder with n_layers=1.",
    "trmf.BackboneTRMF": "Other: forward fits NumPy factors without returning a tensor; impute_missingness later reads and mutates stored data.",
    "ts2vec.ConvBlock": "Internal sublayer of ts2vec_dilated_conv_encoder: one residual unit in the dilation stack.",
    "ts2vec.SamePadConv": "Internal sublayer of ts2vec_dilated_conv_encoder: trims one extra position for even receptive fields.",
    "tsicl.FeedForward": "Internal sublayer of PerceiverEncoder: pointwise residual feed-forward branch.",
    "tsicl.GEGLU": "Internal sublayer of PerceiverEncoder: split-and-gate activation in its feed-forward branch.",
    "tsicl.MLP": "Internal sublayer of ICLearningCrossAttn: pointwise MLP with a sequence of hidden widths.",
    "tsicl.MultiScaleAttention": "Other: the query grid is rank four while its mandatory key/value context is rank three in a different layout.",
    "tsicl.MultiScaleNeRFEncoding": "Internal sublayer of PerceiverEncoder: stacks coordinate encodings at configured frequency bands.",
    "tsicl.MultiheadAttentionBlock": "Internal sublayer of tsicl_encoder: attention block using the encoder's rotary embedding.",
    "tsicl.NeRFEncoding": "Internal sublayer of tsicl_fourier_embedding: deterministic sinusoidal coordinate features.",
    "tsicl.PerceiverEncoder": "Other: task inputs provide no numeric time coordinates aligned to the context and prediction grids.",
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
    "vader.ImplicitImputation": "Other: holds one fill value per time step and feature, started from the means of the training set.",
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
        # Wrapper ops in pypots.nn.blocks.ops name the module classes they adapt.
        for key in entry.get("wraps", ()):
            result[key] = entry["name"]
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
