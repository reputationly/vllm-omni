# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Baking the HyperFlow adapter: layout, and the one identity that must not slip.

HyperFlow's 4 ``endpoint_time_embedder`` modules have no counterpart in the base
checkpoint. The endpoint branch is the **released** embedder plus the adapter's endpoint
delta, while ``time_embedder`` itself is the released embedder plus its *own* delta.

Two plausible-looking mistakes both produce a runnable checkpoint:

* deriving the endpoint after patching the base in place, which folds the base delta into
  the endpoint branch;
* treating the endpoint delta as another patch on the already-fused tensor.

The tiny adapter here is built so those three candidates are numerically distinct, and
the test asserts the exact expected values rather than just "something changed".
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tools.minimax_h3.bake_hyperflow_lora import bake, build_plan, resolve_target

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

# Tiny shapes: timestep input 4 -> hidden 6 -> out 5; 2 heads * 3 head_dim = 6 inner.
_IN, _HID, _OUT = 4, 6, 5
_NHEADS, _HEAD_DIM = 2, 3
_QKV_ROWS = _NHEADS * _HEAD_DIM * 3
_RANK = 2
_SCALE = 1.0  # alpha == rank, so delta is exactly B @ A


def _base_dir(tmp_path):
    """A two-shard pseudo-partition holding the tensors HyperFlow targets."""
    base = tmp_path / "base"
    base.mkdir()

    released_in = torch.arange(_HID * _IN, dtype=torch.float32).reshape(_HID, _IN) / 10
    released_out = torch.arange(_OUT * _HID, dtype=torch.float32).reshape(_OUT, _HID) / 20
    qkv = torch.arange(_QKV_ROWS * _HID, dtype=torch.float32).reshape(_QKV_ROWS, _HID) / 30

    (base / "config.json").write_text(
        json.dumps(
            {
                "num_layers": 1,
                "num_attention_heads": _NHEADS,
                "attention_head_dim": _HEAD_DIM,
                "hidden_size": _HID,
                "ffn_hidden_size": 8,
            }
        )
    )
    # The released embedder carries biases; the endpoint branch has to inherit them.
    bias_in = torch.arange(_HID, dtype=torch.float32) / 100
    bias_out = torch.arange(_OUT, dtype=torch.float32) / 100
    weight_map = {
        "time_embedder.proj_in.weight": "model-00001-of-00002.safetensors",
        "time_embedder.proj_in.bias": "model-00001-of-00002.safetensors",
        "time_embedder.proj_out.weight": "model-00001-of-00002.safetensors",
        "time_embedder.proj_out.bias": "model-00001-of-00002.safetensors",
        "blocks.0.attn.qkv_proj.weight": "model-00002-of-00002.safetensors",
    }
    save_file(
        {
            "time_embedder.proj_in.weight": released_in.clone(),
            "time_embedder.proj_in.bias": bias_in.clone(),
            "time_embedder.proj_out.weight": released_out.clone(),
            "time_embedder.proj_out.bias": bias_out.clone(),
        },
        str(base / "model-00001-of-00002.safetensors"),
        metadata={"format": "pt"},
    )
    save_file(
        {"blocks.0.attn.qkv_proj.weight": qkv.clone()},
        str(base / "model-00002-of-00002.safetensors"),
        metadata={"format": "pt"},
    )
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )
    return base, released_in, released_out, qkv


def _adapter(tmp_path, *, suffix=".weight"):
    """A minimal but structurally faithful HyperFlow-shaped adapter."""
    torch.manual_seed(0)
    tensors = {}

    def pair(module, rows, cols):
        tensors[f"transformer.{module}.lora_A{suffix}"] = torch.randn(_RANK, cols)
        tensors[f"transformer.{module}.lora_B{suffix}"] = torch.randn(rows, _RANK)

    pair("time_embedder.linear_1", _HID, _IN)
    pair("endpoint_time_embedder.linear_1", _HID, _IN)
    pair("time_embedder.linear_2", _OUT, _HID)
    pair("endpoint_time_embedder.linear_2", _OUT, _HID)
    for slot in ("to_q", "to_k", "to_v"):
        pair(f"transformer_blocks.0.attn.{slot}", _NHEADS * _HEAD_DIM, _HID)

    path = tmp_path / "hyperflow.safetensors"
    save_file(
        tensors,
        str(path),
        metadata={
            "lora_alpha": str(_RANK),
            "lora_rank": str(_RANK),
            "hyperflow_gate": "0.25",
            "hyperflow_sigmas": "[1, 0.9, 0.8, 0.7, 0.5, 0.3, 0.15, 0.05, 0]",
        },
    )
    return path


def _delta(adapter, module, rows, cols, *, suffix=".weight"):
    raw = load_file(str(adapter))
    a = raw[f"transformer.{module}.lora_A{suffix}"]
    b = raw[f"transformer.{module}.lora_B{suffix}"]
    return torch.mm(b.float(), a.float()) * _SCALE


@pytest.mark.cpu
def test_resolve_target_separates_base_and_endpoint_branches() -> None:
    assert resolve_target("transformer.time_embedder.linear_1") == (
        "time_embedder.proj_in.weight",
        "time_embedder.proj_in.weight",
        "plain",
    )
    assert resolve_target("transformer.endpoint_time_embedder.linear_1") == (
        "time_embedder.endpoint.proj_in.weight",
        "time_embedder.proj_in.weight",
        "plain",
    )
    assert resolve_target("transformer.transformer_blocks.7.attn.to_k") == (
        "blocks.7.attn.qkv_proj.weight",
        "blocks.7.attn.qkv_proj.weight",
        "k",
    )
    assert resolve_target("transformer.token_refiner.refiner_blocks.1.ff.net.2") == (
        "token_refiner.blocks.1.mlp.fc2.weight",
        "token_refiner.blocks.1.mlp.fc2.weight",
        "plain",
    )


@pytest.mark.cpu
@pytest.mark.parametrize("suffix", [".weight", ".default.weight"])
def test_both_peft_suffix_styles_are_accepted(tmp_path, suffix) -> None:
    adapter = _adapter(tmp_path, suffix=suffix)

    plan = build_plan(adapter, strict=False)

    assert plan.num_modules == 7
    assert plan.gate == pytest.approx(0.25)
    assert plan.rank == _RANK


@pytest.mark.cpu
def test_endpoint_branch_starts_from_the_released_tensor(tmp_path) -> None:
    base, released_in, _, _ = _base_dir(tmp_path)
    adapter = _adapter(tmp_path)
    plan = build_plan(adapter, strict=False)

    out = tmp_path / "baked"
    bake(
        base_dir=base,
        lora_path=adapter,
        out_dir=out,
        plan=plan,
        scale=_SCALE,
        compute_dtype=torch.float32,
    )
    baked = load_file(str(out / "model-00001-of-00002.safetensors"))

    base_delta = _delta(adapter, "time_embedder.linear_1", _HID, _IN)
    endpoint_delta = _delta(adapter, "endpoint_time_embedder.linear_1", _HID, _IN)

    expected_base = released_in + base_delta
    expected_endpoint = released_in + endpoint_delta

    torch.testing.assert_close(baked["time_embedder.proj_in.weight"], expected_base)
    torch.testing.assert_close(baked["time_embedder.endpoint.proj_in.weight"], expected_endpoint)

    # The two wrong-but-runnable candidates must both be absent.
    assert not torch.allclose(baked["time_embedder.endpoint.proj_in.weight"], expected_base + endpoint_delta)
    assert not torch.allclose(baked["time_embedder.endpoint.proj_in.weight"], expected_base)
    # And the endpoint stays fp32 even though the block tensors are not.
    assert baked["time_embedder.endpoint.proj_in.weight"].dtype == torch.float32


@pytest.mark.cpu
def test_new_tensors_are_registered_in_the_index(tmp_path) -> None:
    base, _, _, _ = _base_dir(tmp_path)
    adapter = _adapter(tmp_path)
    plan = build_plan(adapter, strict=False)

    out = tmp_path / "baked"
    bake(base_dir=base, lora_path=adapter, out_dir=out, plan=plan, scale=_SCALE, compute_dtype=torch.float32)

    document = json.loads((out / "model.safetensors.index.json").read_text())
    weight_map = document["weight_map"]

    assert "time_embedder.endpoint.proj_in.weight" in weight_map
    assert "time_embedder.endpoint.proj_out.weight" in weight_map
    assert weight_map["time_embedder.endpoint.proj_in.weight"] == weight_map["time_embedder.proj_in.weight"]
    assert document["metadata"]["total_size"] > 0


@pytest.mark.cpu
def test_qkv_deltas_merge_into_one_interleaved_tensor(tmp_path) -> None:
    base, _, _, qkv = _base_dir(tmp_path)
    adapter = _adapter(tmp_path)
    plan = build_plan(adapter, strict=False)

    out = tmp_path / "baked"
    bake(base_dir=base, lora_path=adapter, out_dir=out, plan=plan, scale=_SCALE, compute_dtype=torch.float32)

    baked = load_file(str(out / "model-00002-of-00002.safetensors"))["blocks.0.attn.qkv_proj.weight"]
    assert baked.shape == (_QKV_ROWS, _HID)

    deltas = {
        slot: _delta(adapter, f"transformer_blocks.0.attn.to_{slot}", _NHEADS * _HEAD_DIM, _HID)
        for slot in ("q", "k", "v")
    }
    # The partition stores q/k/v per-head interleaved: [h0 q, h0 k, h0 v, h1 q, ...].
    expected = qkv.clone()
    for head in range(_NHEADS):
        span = slice(head * _HEAD_DIM, (head + 1) * _HEAD_DIM)
        for offset, slot in enumerate(("q", "k", "v")):
            row = (head * 3 + offset) * _HEAD_DIM
            expected[row : row + _HEAD_DIM] += deltas[slot][span]

    torch.testing.assert_close(baked, expected)


@pytest.mark.cpu
def test_strict_mode_rejects_an_incomplete_adapter(tmp_path) -> None:
    adapter = _adapter(tmp_path)

    # Rank is the first strict gate this tiny adapter fails; the block-count check
    # lives right behind it and is covered by the same flag.
    with pytest.raises(ValueError, match="expected rank 256"):
        build_plan(adapter, strict=True)


@pytest.mark.cpu
def test_missing_base_target_is_reported(tmp_path) -> None:
    base, _, _, _ = _base_dir(tmp_path)
    adapter = _adapter(tmp_path)
    plan = build_plan(adapter, strict=False)
    # Point the plan at a tensor the base does not have.
    plan.targets["blocks.0.attn.qkv_proj.weight"].released_key = "blocks.9.attn.qkv_proj.weight"

    with pytest.raises(SystemExit, match="do not exist in the base"):
        bake(
            base_dir=base,
            lora_path=adapter,
            out_dir=tmp_path / "baked",
            plan=plan,
            scale=_SCALE,
            compute_dtype=torch.float32,
        )


@pytest.mark.cpu
def test_new_branch_inherits_the_released_biases(tmp_path) -> None:
    """The adapter only carries weight deltas, but the endpoint module owns biases too.

    Omitting them leaves two parameters uninitialised, and vLLM refuses the checkpoint with
    "these weights were not initialized from checkpoint". Found by serving the real
    partition -- the tiny load test had fed every parameter by name, so it could not see it.
    """
    base, _, _, _ = _base_dir(tmp_path)
    adapter = _adapter(tmp_path)
    plan = build_plan(adapter, strict=False)

    out = tmp_path / "baked"
    bake(base_dir=base, lora_path=adapter, out_dir=out, plan=plan, scale=_SCALE, compute_dtype=torch.float32)
    baked = load_file(str(out / "model-00001-of-00002.safetensors"))
    released = load_file(str(base / "model-00001-of-00002.safetensors"))

    for stem in ("proj_in", "proj_out"):
        key = f"time_embedder.endpoint.{stem}.bias"
        assert key in baked, f"{key} was not written"
        torch.testing.assert_close(baked[key], released[f"time_embedder.{stem}.bias"])

    document = json.loads((out / "model.safetensors.index.json").read_text())
    for stem in ("proj_in", "proj_out"):
        assert f"time_embedder.endpoint.{stem}.bias" in document["weight_map"]
