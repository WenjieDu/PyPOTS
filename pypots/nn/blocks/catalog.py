"""Declarative contracts for composable blocks.

Task dimensions are B (batch), T (n_steps), F (n_features), H (n_pred_steps),
and K (n_pred_features). Internal dimensions are C (channel count), D (hidden width),
L (sequence length), and P (number of patches). Shapes list axes in tensor order.
Layout describes the input and, unless overridden on the output, the result.
The swap layout accepts either rank-three series layout and flips it.

``mixes_channels`` states whether one output value can depend on more than one
channel (feature) of the series the block receives. Blocks that fold channels
into the batch axis (PatchTST) or act along time only keep channels independent.
Contract tests check every value by perturbing a single input channel.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

_TASKS = ["forecasting", "imputation"]
_CLASSIFICATION_TASKS = [*_TASKS, "classification"]
_ENCODER_PARAMS = {
    "n_layers": {"type": "int", "min": 1, "default": 2},
    "n_heads": {"type": "int", "min": 1, "default": 2},
    "d_ffn": {"type": "int", "min": 1, "default": 128},
    "dropout": {"type": "float", "min": 0, "max": 1, "default": 0.1},
    "attn_dropout": {"type": "float", "min": 0, "max": 1, "default": 0.1},
}
_ENCODER_DERIVED = {"d_model": "D", "d_k": "D // n_heads", "d_v": "D // n_heads"}
_ENCODER_TEST_PARAMS = {"n_layers": 1, "n_heads": 2, "d_ffn": 16}
_PATCH_COUNT = "(L + padding - patch_size) // patch_stride + 1"

CATALOG = [
    {
        "name": "feature_linear",
        "layout": "time-first",
        "target": "pypots.nn.blocks.ops:FeatureLinear",
        "summary": "Project the feature axis at every time step.",
        "mixes_channels": True,
        "tasks": _TASKS,
        "params": {"d_out": {"type": "int", "min": 1}},
        "derived_params": {"d_in": "D"},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "L", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "L", "d_out"], "select": None},
        "notes": "Supply finite values. This block takes no mask.",
        "test_dims": {"B": 3, "L": 7, "D": 5},
        "test_params": {"d_out": 3},
    },
    {
        "name": "mlp",
        "layout": "time-first",
        "target": "pypots.nn.blocks.ops:MLP",
        "summary": "Apply a one-hidden-layer MLP at each time step.",
        "mixes_channels": True,
        "tasks": _TASKS,
        "params": {
            "d_out": {"type": "int", "min": 1},
            "d_hidden": {"type": "int", "min": 1, "default": 32},
            "activation": {"type": "str", "choices": ["relu", "gelu"], "default": "relu"},
            "dropout": {"type": "float", "min": 0, "max": 1, "default": 0},
        },
        "derived_params": {"d_in": "D"},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "L", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "L", "d_out"], "select": None},
        "notes": "Supply finite values. This block takes no mask.",
        "test_dims": {"B": 3, "L": 7, "D": 5},
        "test_params": {"d_out": 3, "d_hidden": 9, "activation": "gelu", "dropout": 0.1},
    },
    {
        "name": "patchtst_embedding",
        "layout": "channel-first",
        "target": "pypots.nn.modules.patchtst:PatchEmbedding",
        "summary": "Unfold each channel into overlapping patches and embed them.",
        "mixes_channels": False,
        "tasks": _CLASSIFICATION_TASKS,
        "params": {
            "patch_size": {"type": "int", "min": 1},
            "patch_stride": {"type": "int", "min": 1},
            "padding": {"type": "int", "min": 0, "default": 0},
            "dropout": {"type": "float", "min": 0, "max": 1, "default": 0},
            "positional_embedding": {"type": "bool", "default": True},
        },
        "derived_params": {"d_model": "D"},
        "constraints": [
            "L + padding >= patch_size",
            "(D % 2) * positional_embedding == 0",
            f"({_PATCH_COUNT}) * positional_embedding <= 1000",
        ],
        "inputs": [{"name": "x", "shape": ["B", "C", "L"]}],
        "call_kwargs": {},
        "output": {"shape": ["B * C", _PATCH_COUNT, "D"], "select": None, "layout": "time-first"},
        "notes": (
            "Supply finite channel-first values with no mask. Padding repeats the last time step. "
            "Positional embeddings require even D and at most 1000 patches. "
            "The PatchTST encoder expects D channels per sample."
        ),
        "test_dims": {"B": 3, "L": 11, "C": 5, "D": 8},
        "test_params": {"patch_size": 4, "patch_stride": 2, "padding": 2},
    },
    {
        "name": "patchtst_encoder",
        "layout": "time-first",
        "target": "pypots.nn.modules.patchtst:PatchtstEncoder",
        "summary": "Encode patches and restore the batch and latent-channel axes.",
        "mixes_channels": False,
        "tasks": _CLASSIFICATION_TASKS,
        "params": _ENCODER_PARAMS,
        "derived_params": _ENCODER_DERIVED,
        "constraints": ["d_model % n_heads == 0"],
        "inputs": [{"name": "x", "shape": ["B * D", "P", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "D", "D", "P"], "select": 0, "layout": "patch-encoded"},
        "notes": (
            "Supply finite patch embeddings. The flattened first axis must hold D channels per sample, "
            "and the two output D axes are channel and embedding width, respectively. "
            "The catalog call uses no attention mask."
        ),
        "test_dims": {"B": 3, "P": 5, "D": 8},
        "test_params": _ENCODER_TEST_PARAMS,
    },
    {
        "name": "patchtst_prediction_head",
        "layout": "patch-encoded",
        "target": "pypots.nn.modules.patchtst:PredictionHead",
        "summary": "Flatten each channel's patch encodings and project them to the forecast horizon.",
        "mixes_channels": False,
        "tasks": _TASKS,
        "params": {
            "n_steps_forecast": {"type": "int", "min": 1},
            "head_dropout": {"type": "float", "min": 0, "max": 1, "default": 0},
        },
        "derived_params": {"d_model": "D", "n_patches": "P"},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "D", "D", "P"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "n_steps_forecast", "D"], "select": None, "layout": "time-first"},
        "notes": (
            "Follows patchtst_encoder. The second input axis holds the D folded channels and the third the embedding "
            "width; one linear layer is shared by all channels, so channels stay independent."
        ),
        "test_dims": {"B": 3, "D": 8, "P": 5},
        "test_params": {"n_steps_forecast": 4},
    },
    {
        "name": "saits_embedding",
        "layout": "time-first",
        "target": "pypots.nn.modules.saits:SaitsEmbedding",
        "summary": "Project values and their observation mask into a hidden sequence.",
        "mixes_channels": True,
        "tasks": _CLASSIFICATION_TASKS,
        "params": {
            "with_pos": {"type": "bool", "default": True},
            "dropout": {"type": "float", "min": 0, "max": 1, "default": 0},
        },
        "derived_params": {"d_in": "2 * F", "d_out": "D", "n_max_steps": "T"},
        "constraints": ["(D % 2) * with_pos == 0"],
        "inputs": [{"name": "X", "shape": ["B", "T", "F"]}, {"name": "missing_mask", "shape": ["B", "T", "F"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "T", "D"], "select": None},
        "notes": (
            "Supply finite X with zero placeholders for missing values and a same-shape mask with 1 for observed "
            "and 0 for missing. Positional encoding requires even D and is sized from T."
        ),
        "test_dims": {"B": 3, "T": 7, "F": 5, "D": 8},
        "test_params": {"with_pos": True, "dropout": 0.1},
    },
    {
        "name": "swap_axes",
        "layout": "swap",
        "target": "pypots.nn.blocks.ops:SwapAxes",
        "summary": "Swap the two non-batch axes of a rank-three tensor.",
        "mixes_channels": False,
        "tasks": _TASKS,
        "params": {},
        "derived_params": {},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "L", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "D", "L"], "select": None},
        "notes": "Switch between time-first and channel-first layouts. This block has no parameters or mask.",
        "test_dims": {"B": 3, "L": 7, "D": 5},
        "test_params": {},
    },
    {
        "name": "tcn_temporal_block",
        "layout": "channel-first",
        "target": "pypots.nn.modules.tcn.layers:TemporalBlock",
        "summary": "Apply a length-preserving causal dilated convolution block.",
        "mixes_channels": True,
        "tasks": _TASKS,
        "params": {
            "n_outputs": {"type": "int", "min": 1},
            "kernel_size": {"type": "int", "min": 2, "default": 2},
            "dilation": {"type": "int", "min": 1, "default": 1},
            "dropout": {"type": "float", "min": 0, "max": 1, "default": 0.2},
        },
        "derived_params": {"n_inputs": "D", "stride": 1, "padding": "(kernel_size - 1) * dilation"},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "D", "L"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "n_outputs", "L"], "select": None},
        "notes": "Supply finite channel-first values with no mask. The chomp layer requires positive padding.",
        "test_dims": {"B": 3, "L": 7, "D": 5},
        "test_params": {"n_outputs": 3, "kernel_size": 3, "dilation": 2},
    },
    {
        "name": "tide_residual_block",
        "layout": "time-first",
        "target": "pypots.nn.modules.tide:ResBlock",
        "summary": "Project each step with a residual MLP and layer normalization.",
        "mixes_channels": True,
        "tasks": _TASKS,
        "params": {
            "hidden_dim": {"type": "int", "min": 1, "default": 32},
            "output_dim": {"type": "int", "min": 1},
            "dropout": {"type": "float", "min": 0, "max": 1, "default": 0.1},
            "bias": {"type": "bool", "default": True},
        },
        "derived_params": {"input_dim": "D"},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "L", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "L", "output_dim"], "select": None},
        "notes": "Supply finite values. This block takes no mask.",
        "test_dims": {"B": 3, "L": 7, "D": 5},
        "test_params": {"hidden_dim": 9, "output_dim": 3},
    },
    {
        "name": "time_linear",
        "layout": "time-first",
        "target": "pypots.nn.blocks.ops:TimeLinear",
        "summary": "Apply one shared linear projection along the time axis.",
        "mixes_channels": False,
        "tasks": _TASKS,
        "params": {"out_len": {"type": "int", "min": 1}},
        "derived_params": {"in_len": "L"},
        "constraints": [],
        "inputs": [{"name": "x", "shape": ["B", "L", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "out_len", "D"], "select": None},
        "notes": "Supply finite values. This block takes no mask.",
        "test_dims": {"B": 3, "L": 7, "D": 5},
        "test_params": {"out_len": 3},
    },
    {
        "name": "transformer_encoder",
        "layout": "time-first",
        "target": "pypots.nn.modules.transformer:TransformerEncoder",
        "summary": "Encode a sequence with stacked self-attention layers.",
        "mixes_channels": True,
        "tasks": _CLASSIFICATION_TASKS,
        "params": _ENCODER_PARAMS,
        "derived_params": _ENCODER_DERIVED,
        "constraints": ["d_model % n_heads == 0"],
        "inputs": [{"name": "x", "shape": ["B", "L", "D"]}],
        "call_kwargs": {},
        "output": {"shape": ["B", "L", "D"], "select": 0},
        "notes": "Supply finite embeddings. The catalog call uses no attention mask.",
        "test_dims": {"B": 3, "L": 7, "D": 8},
        "test_params": _ENCODER_TEST_PARAMS,
    },
]
