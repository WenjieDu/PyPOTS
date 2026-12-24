"""Generated contracts for the composable neural network blocks."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import subprocess
import sys

import pytest
import torch

from pypots.nn import blocks
from pypots.nn.blocks.shapes import evaluate


def test_catalog_schema_and_independent_results():
    blocks.validate_catalog()
    summaries = blocks.list_blocks()
    assert any(summary["name"] == "swap_axes" for summary in summaries)
    summaries[0]["tasks"].clear()
    entry = blocks.get_block("saits_embedding")
    entry["inputs"][0]["shape"].clear()
    assert blocks.list_blocks()[0]["tasks"]
    assert blocks.get_block("saits_embedding")["inputs"][0]["shape"] == ["B", "T", "F"]
    with pytest.raises(KeyError, match="transformer_encoder"):
        blocks.get_block("transformer_encodr")


@pytest.mark.parametrize("layout", ["diagonal", []])
def test_catalog_rejects_invalid_layout(monkeypatch, layout):
    entry = next(entry for entry in blocks.CATALOG if entry["name"] == "feature_linear")
    monkeypatch.setitem(entry, "layout", layout)
    with pytest.raises(ValueError, match="feature_linear.*layout"):
        blocks.validate_catalog()


@pytest.mark.parametrize("summary", blocks.list_blocks(), ids=lambda summary: summary["name"])
def test_block_forward_backward_and_eval(summary):
    name = summary["name"]
    entry = blocks.get_block(name)
    dims, params = entry["test_dims"], entry["test_params"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        args = [torch.randn(*(evaluate(axis, dims) for axis in item["shape"])) for item in entry["inputs"]]
        input_names = [item["name"] for item in entry["inputs"]]
        if "missing_mask" in input_names:
            mask_index = input_names.index("missing_mask")
            observed = (args[mask_index] > 0).to(args[0].dtype)
            raw = args[0].masked_fill(observed == 0, float("nan"))
            assert raw.isnan().any() and observed.any()
            args[0], args[mask_index] = raw.nan_to_num(), observed

        differentiable = [arg.requires_grad_() for arg, key in zip(args, input_names) if key != "missing_mask"]
        block = blocks.build_block(name, dims, **params)
        output = block(*args)
        expected = blocks.infer_output_shape(name, dims, params)
        outputs = output if isinstance(expected, dict) else (output,)
        shapes = list(expected.values()) if isinstance(expected, dict) else [expected]
        assert all(isinstance(tensor, torch.Tensor) for tensor in outputs) and len(outputs) == len(shapes)
        assert [list(tensor.shape) for tensor in outputs] == shapes
        assert all(tensor.isfinite().all() for tensor in outputs)

        sum(tensor.square().mean() for tensor in outputs).backward()
        input_grads = [arg.grad for arg in differentiable if arg.grad is not None]
        assert all(grad.isfinite().all() for grad in input_grads)
        assert any(grad.count_nonzero() for grad in input_grads)
        parameters = list(block.parameters())
        if parameters:
            gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
            assert all(grad.isfinite().all() for grad in gradients)
            assert any(grad.count_nonzero() for grad in gradients)

        block.eval()
        with torch.no_grad():
            torch.testing.assert_close(block(*args), block(*args), rtol=0, atol=0)


@pytest.mark.parametrize("summary", blocks.list_blocks(), ids=lambda summary: summary["name"])
def test_block_rejects_unknown_and_derived_params(summary):
    name = summary["name"]
    entry = blocks.get_block(name)
    dims, params = entry["test_dims"], entry["test_params"]
    with pytest.raises(ValueError, match="unknown parameter.*extra"):
        blocks.build_block(name, dims, **params, extra=1)
    if entry["derived_params"]:
        derived = next(iter(entry["derived_params"]))
        with pytest.raises(ValueError, match=rf"{derived}.*derived"):
            blocks.build_block(name, dims, **params, **{derived: 1})


@pytest.mark.parametrize(
    "name,dims,params,detail",
    [
        ("transformer_encoder", {"B": 3, "L": 7, "D": 8}, {"n_heads": 3}, "n_heads"),
        ("saits_embedding", {"B": 3, "T": 7, "F": 3, "D": 5}, {}, "with_pos"),
        ("patchtst_embedding", {"B": 3, "L": 7, "C": 3, "D": 8}, {"patch_size": 10, "patch_stride": 1}, "patch_size"),
        ("patchtst_embedding", {"B": 3, "L": 1001, "C": 3, "D": 8}, {"patch_size": 1, "patch_stride": 1}, "1000"),
    ],
)
def test_constraints_fail_before_import(name, dims, params, detail, monkeypatch):
    def unexpected_import(module):
        pytest.fail(f"Imported {module} before validating {name}")

    monkeypatch.setattr(blocks, "import_module", unexpected_import)
    for run in (
        lambda: blocks.build_block(name, dims, **params),
        lambda: blocks.infer_output_shape(name, dims, params),
    ):
        with pytest.raises(ValueError, match=rf"{name}.*constraint.*{detail}"):
            run()


@pytest.mark.parametrize(
    "params,detail",
    [({}, "required.*d_out"), ({"d_out": True}, "d_out.*int"), ({"d_out": 0}, "d_out.*>= 1")],
)
def test_invalid_feature_linear_parameters(params, detail):
    with pytest.raises(ValueError, match=detail):
        blocks.infer_output_shape("feature_linear", {"B": 3, "L": 5, "D": 7}, params)


def test_patch_axes_and_optional_positional_encoding():
    embed = blocks.get_block("patchtst_embedding")
    encoder = blocks.get_block("patchtst_encoder")
    embed_dims = {"B": 3, "L": 9, "C": 5, "D": 5}
    enc_dims = {"B": 3, "P": 7, "D": 5}
    embed_params = {"patch_size": 3, "patch_stride": 1, "positional_embedding": False}
    encode = blocks.build_block(encoder["name"], enc_dims, n_heads=1).eval()
    patch = blocks.build_block(embed["name"], embed_dims, **embed_params).eval()
    assert blocks.infer_output_shape(embed["name"], embed_dims, embed_params) == [15, 7, 5]
    assert blocks.infer_output_shape(encoder["name"], enc_dims, {"n_heads": 1}) == [3, 5, 5, 7]
    with torch.no_grad():
        assert list(encode(patch(torch.randn(3, 5, 9))).shape) == [3, 5, 5, 7]


def test_saits_position_table_matches_time_axis():
    dims = {"B": 1, "T": 1001, "F": 1, "D": 2}
    block = blocks.build_block("saits_embedding", dims)
    assert list(block(torch.zeros(1, 1001, 1), torch.ones(1, 1001, 1)).shape) == [1, 1001, 2]
    assert blocks.infer_output_shape("saits_embedding", {**dims, "D": 3}, {"with_pos": False}) == [1, 1001, 3]


def test_ts2vec_encoder_masks_nan_without_changing_input():
    block = blocks.build_block("ts2vec_encoder", {"B": 2, "L": 7, "D": 3}, n_pred_features=4).eval()
    x = torch.randn(2, 7, 3)
    x[0, 0, 1] = float("nan")
    x.requires_grad_()
    output = block(x)
    assert output.isfinite().all()
    output.square().mean().backward()
    assert x.isnan().sum() == 1
    assert x.grad.isfinite().all() and x.grad[0, 0].count_nonzero() == 0


def test_times_block_constant_series_excludes_dc():
    from pypots.nn.modules.timesnet.layers import FFT_for_Period

    periods, _ = FFT_for_Period(torch.ones(3, 8, 5), k=4)
    assert sorted(periods) == [2, 2, 4, 8]


def test_python_queries_and_shape_inference_stay_lightweight():
    program = """
import sys
from pypots.nn.blocks import get_block, infer_output_shape, list_blocks, validate_catalog
validate_catalog()
for summary in list_blocks():
    entry = get_block(summary['name'])
    infer_output_shape(entry['name'], entry['test_dims'], entry['test_params'])
    assert entry['target'].split(':')[0] not in sys.modules
assert 'torch' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program], check=False, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_integer_shape_and_constraint_expressions():
    dims = {"B": 3, "T": 13, "patch_size": 5, "stride": 2}
    assert evaluate("B * ((T - patch_size) // stride + 1)", dims) == 15
    assert evaluate("-B + +T", dims) == 10
    assert evaluate(3, dims) == 3
    assert evaluate("(T - patch_size) % stride == 0", dims, constraint=True) is True
    assert evaluate("T <= patch_size", dims, constraint=True) is False


@pytest.mark.parametrize(
    "expr,constraint",
    [
        ("T.__class__", False),
        ("abs(T)", False),
        ("unknown", False),
        ("T / 2", False),
        ("T ** 2", False),
        ("T % 2", False),
        ("T == 2", False),
        ("T // 0", False),
        ("True", False),
        ("1.5", False),
        ("T[0]", False),
        ("T > 0 and T < 10", True),
        ("T > 0 if T else False", True),
    ],
)
def test_evaluator_rejects_unsupported_expressions(expr, constraint):
    with pytest.raises(ValueError):
        evaluate(expr, {"T": 7}, constraint=constraint)


def _channel_lanes(tensor, layout, batch):
    # Folded layouts group each sample's channels in contiguous batch rows.
    if tensor.shape[0] != batch:
        return tensor[: tensor.shape[0] // batch].unbind()
    if layout == "heads-time-first":
        return tuple(lane for head in tensor[0].unbind(1) for lane in head.unbind(1))
    if layout in {"heads-first", "head-channels-first"}:
        axis = 1 if layout == "heads-first" else 0
        return tuple(lane for head in tensor[0].unbind() for lane in head.unbind(axis))
    return tensor[0].unbind(1 if layout in {"time-first", "swap", "any"} else 0)


@pytest.mark.parametrize("summary", blocks.list_blocks(), ids=lambda summary: summary["name"])
def test_mixes_channels_matches_behaviour(summary):
    name = summary["name"]
    entry = blocks.get_block(name)
    dims, params = entry["test_dims"], entry["test_params"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        args = [torch.randn(*(evaluate(axis, dims) for axis in item["shape"])) for item in entry["inputs"]]
        tested_inputs = []
        for index, item in enumerate(entry["inputs"]):
            if item["name"] == "missing_mask":
                args[index].fill_(1)
            else:
                tested_inputs.append(index)

        block = blocks.build_block(name, dims, **params).eval()
        for parameter in block.parameters():
            if not parameter.any():  # what starts at zero, such as SeFT's queries, may mix channels after training
                torch.nn.init.normal_(parameter)
        layout = entry["layout"]
        ports = entry["output"].get("ports")
        port_specs = list(ports.values()) if ports else [entry["output"]]
        changed = 0
        with torch.no_grad():
            result = block(*args)
            before = result if ports else (result,)
            for index in tested_inputs:
                perturbed = args.copy()
                perturbed[index] = args[index].clone()
                lane = _channel_lanes(perturbed[index], layout, dims["B"])[0]
                lane.add_(torch.randn_like(lane))
                result = block(*perturbed)
                after = result if ports else (result,)
                for spec, port_before, port_after in zip(port_specs, before, after, strict=True):
                    output_layout = spec.get("layout", layout)
                    if output_layout == "swap":
                        output_layout = "channel-first"
                    lanes = zip(
                        _channel_lanes(port_before, output_layout, dims["B"]),
                        _channel_lanes(port_after, output_layout, dims["B"]),
                        strict=True,
                    )
                    changed = max(changed, sum(bool((b - a).abs().max() > 1e-6) for b, a in lanes))
    assert changed >= 1, f"{name}: perturbing one channel changed no output"
    assert (changed >= 2) == entry["mixes_channels"], f"{name}: {changed} output channels changed"
