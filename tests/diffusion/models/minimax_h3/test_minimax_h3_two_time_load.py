# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""End-to-end load of a baked two-time partition through the real DiT.

This is the test that proves "a baked HyperFlow partition is loadable", as opposed to
"the mapping in the bake tool looks right". It builds a genuine ``MiniMaxH3DiTModel``
with the smallest architecture the constructor accepts, installs two-time conditioning
the way the pipeline does (``enable_two_time(gate, copy_released=False)``, i.e. *before*
the weight stream), then pushes a synthetic checkpoint through ``load_weights`` and
``post_load_weights``.

Marked GPU: the diffusion attention-backend selector has no CPU implementation, so a real
DiT cannot be constructed on a CPU-only runner. The architecture is tiny -- this costs
one GPU and a few seconds, not 62 GB.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test

# The platform mark goes through hardware_test so the runner can match it; CPU has no
# SKU but a real DiT still needs one accelerator.
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

# Smallest arch the constructor accepts: 2 heads * 4 head_dim = 8 inner.
_CFG = {
    "num_layers": 1,
    "num_refiner_layers": 1,
    "hidden_size": 8,
    "num_attention_heads": 2,
    "attention_head_dim": 4,
    "ffn_hidden_size": 16,
    "in_channels": 2,
    "audio_in_channels": 4,
    "freq_dim": 6,
    "time_embed_hidden_dim": 12,
    "time_embed_dim": 10,
    "text_dim": 8,
    "rope_freq_dim": 4,
    # The released class name keeps the native (partition) loading path.
    "_class_name": "MiniMaxH3DiTModel",
}


class _Config:
    """Tolerant stand-in for ``OmniDiffusionConfig``; only a handful of fields matter."""

    def __init__(self) -> None:
        self.tf_model_config = dict(_CFG)
        # Two-time conditioning is incompatible with the AdaLN sidecar, so disable it.
        self.cache_config = {"minimax_h3_adaln_cache": False}
        self.quantization_config = None
        self.diffusion_offload_config = None
        self.step_execution = False
        self.dlo_use_allgather = True
        self.pin_cpu_memory = True
        self.dlo_resident_layers = 0
        self.parallel_config = SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            sequence_parallel_size=1,
            ulysses_degree=1,
            ring_degree=1,
            cfg_parallel_size=1,
            text_encoder_tp_size=1,
            vae_patch_parallel_size=1,
            use_hsdp=False,
            hsdp_shard_size=-1,
            hsdp_shard_layers=-1,
            hsdp_replicate_size=1,
            vae_parallel_mode="tile",
        )


@pytest.fixture(scope="module")
def _dist_env():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29598")

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=device))):
        if not torch.distributed.is_initialized():
            init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
        ensure_model_parallel_initialized(1, 1)
        yield


def _build():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    return MiniMaxH3DiTModel(_Config(), diffusers_weights=False)


def _checkpoint(model, *, with_endpoint: bool):
    """Every parameter the model declares, plus optionally the endpoint branch."""
    tensors = []
    for name, param in model.named_parameters():
        if not with_endpoint and name.startswith("time_embedder.endpoint."):
            continue
        tensors.append((name, torch.full_like(param.data, 0.5, dtype=torch.float32)))
    return tensors


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_enable_two_time_writes_the_delivery_flag(_dist_env) -> None:
    model = _build()

    model.enable_two_time(0.25, copy_released=False)
    assert model._two_time_endpoint_from_checkpoint is True

    other = _build()
    other.enable_two_time(0.25, copy_released=True)
    assert other._two_time_endpoint_from_checkpoint is False


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_baked_partition_loads_and_validates(_dist_env) -> None:
    model = _build()
    model.enable_two_time(0.25, copy_released=False)

    # The endpoint module must exist *before* the tensors stream in.
    names = {name for name, _ in model.named_parameters()}
    assert "time_embedder.endpoint.proj_in.weight" in names
    assert "time_embedder.proj_in.weight" in names

    loaded = model.load_weights(_checkpoint(model, with_endpoint=True))
    assert "time_embedder.endpoint.proj_in.weight" in loaded
    assert "time_embedder.endpoint.proj_out.weight" in loaded

    model.post_load_weights()  # must not raise

    # fp32 held for both branches.
    params = dict(model.named_parameters())
    for name in (
        "time_embedder.proj_in.weight",
        "time_embedder.endpoint.proj_in.weight",
        "time_embedder.endpoint.proj_out.weight",
    ):
        assert params[name].dtype == torch.float32


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_declared_two_time_without_endpoint_tensors_is_rejected(_dist_env) -> None:
    model = _build()
    model.enable_two_time(0.25, copy_released=False)

    model.load_weights(_checkpoint(model, with_endpoint=False))

    with pytest.raises(ValueError, match="endpoint branch was never loaded"):
        model.post_load_weights()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_endpoint_tensors_without_two_time_are_rejected(_dist_env) -> None:
    # A partition that ships endpoint tensors but forgets `_minimax_h3.two_time` would
    # otherwise have them skipped with a warning and run on a random endpoint branch.
    model = _build()

    with pytest.raises(ValueError, match="no endpoint module"):
        model.load_weights([("time_embedder.endpoint.proj_in.weight", torch.zeros(12, 6, dtype=torch.float32))])


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_wrapped_model_still_accepts_released_checkpoint_keys(_dist_env) -> None:
    released_names = {name for name, _ in _build().named_parameters() if "time_embedder" in name}
    assert released_names  # sanity: the unwrapped model has embedder params

    model = _build()
    model.enable_two_time(0.25, copy_released=False)
    wrapped_names = {name for name, _ in model.named_parameters()}

    missing = sorted(released_names - wrapped_names)
    assert not missing, f"enabling two-time renamed these checkpoint keys out of existence: {missing}"
