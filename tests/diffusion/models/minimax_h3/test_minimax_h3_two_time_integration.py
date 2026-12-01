# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Two-time conditioning against the *real* ``MiniMaxH3TimeEmbedder``.

The stub-based tests prove the plumbing; these prove the thing that actually broke when
the plumbing met vLLM. ``copy.deepcopy`` -- what the upstream reference uses to snapshot
the released embedder -- raises ``TypeError`` on a real H3 embedder, because
``BasevLLMParameter.__deepcopy__`` calls ``type(self)(...)`` with three positional
arguments against a ``__new__`` that takes two. So the endpoint branch is built as a
fresh module plus ``load_state_dict`` instead, and that is what these tests pin.

The model is kept tiny (hidden 8, head dim 4, 1 layer worth of embedder) so this stays a
CPU test; only the embedder is exercised, not a full DiT, which needs an ``od_config``.
"""

import copy
import os

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_GATE = 0.25


@pytest.fixture(scope="module", autouse=True)
def _cpu_parallel_env():
    """Give the real embedder a vLLM config context and a 1-way TP group.

    Mirrors ``tests/helpers/fixtures/config.py::default_vllm_config`` plus a gloo process
    group, so this module also runs outside the repo ``conftest`` (e.g. when the module is
    bind-mounted into a container). Both steps are guarded to stay idempotent when the
    session fixtures have already done them.
    """

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29595")

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        if not torch.distributed.is_initialized():
            init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
        ensure_model_parallel_initialized(1, 1)
        yield


def _arch():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTArchConfig,
    )

    return MiniMaxH3DiTArchConfig(
        num_layers=1,
        token_refiner_num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        attention_head_dim=4,
        ffn_hidden_size=16,
        latents_dim=2,
        audio_latents_dim=4,
        timestep_input_dim=6,
        time_embed_hidden_size=12,
        time_embed_dim=10,
        text_dim=8,
        rope_inv_freq_len=4,
    )


def _real_embedder():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3TimeEmbedder,
    )

    base = MiniMaxH3TimeEmbedder(_arch(), prefix="time_embedder")
    # vLLM's tensor-parallel linears allocate their parameters uninitialised, so relying
    # on `add_(0.5)` yields NaN or garbage depending on the allocator -- these tests were
    # intermittently red because of it. Overwrite with a deterministic ramp instead, which
    # also keeps the branch distinguishable from the base.
    with torch.no_grad():
        for param in base.parameters():
            ramp = torch.arange(param.numel(), dtype=torch.float32).reshape(param.shape)
            param.copy_(ramp / max(param.numel(), 1))
    return base


class _Holder(torch.nn.Module):
    def __init__(self, embedder: torch.nn.Module) -> None:
        super().__init__()
        self.time_embedder = embedder


@pytest.mark.cpu
def test_deepcopy_of_a_real_embedder_is_unsupported() -> None:
    # This is the whole reason `wrap` takes a factory. If it ever starts working, the
    # factory is still correct -- but the docstring explaining it is not, so fail loudly.
    base = _real_embedder()

    with pytest.raises(TypeError):
        copy.deepcopy(base)


@pytest.mark.cpu
def test_engine_factory_reproduces_the_released_embedder() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        _build_endpoint_embedder,
    )

    base = _real_embedder()
    endpoint = _build_endpoint_embedder(_arch(), base)

    assert [(n, tuple(p.shape)) for n, p in endpoint.named_parameters()] == [
        (n, tuple(p.shape)) for n, p in base.named_parameters()
    ]
    for before, after in zip(base.parameters(), endpoint.parameters()):
        torch.testing.assert_close(after, before, atol=0, rtol=0)

    # A value copy, not an alias: moving the base must leave the endpoint alone.
    with torch.no_grad():
        for param in base.parameters():
            param.add_(1.0)
    assert not all(torch.equal(a, b) for a, b in zip(base.parameters(), endpoint.parameters()))


@pytest.mark.cpu
def test_real_embedder_stays_fp32_and_wraps_with_the_gate() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3TwoTimeEmbedder,
        _build_endpoint_embedder,
    )

    base = _real_embedder()
    assert base.proj_in.weight.dtype == torch.float32

    holder = _Holder(base)
    embedder = MiniMaxH3TwoTimeEmbedder.wrap(
        holder,
        gate=_GATE,
        build_endpoint=lambda emb: _build_endpoint_embedder(_arch(), emb),
    )

    t = torch.tensor([0.2, 0.5])
    r = torch.tensor([0.3, 0.6])
    with embedder.endpoint_context(r):
        out = embedder(t)

    expected = base(t) + _GATE * (embedder.endpoint(r) - base(t))
    torch.testing.assert_close(out, expected)
    assert out.shape == (2, 10)
    assert out.dtype == torch.float32
    assert embedder.proj_in is base.proj_in


@pytest.mark.cpu
def test_wrap_preserves_the_released_parameter_paths() -> None:
    """Wrapping must not move the released projections.

    Weight loading matches on full dotted names and the native path only *warns* on
    unknown ones, so nesting the released embedder under ``base.`` would make every
    released tensor silently miss and leave the branch on uninitialised memory. The
    wrapper therefore adopts ``proj_in`` / ``proj_out`` in place and adds only the new
    ``endpoint.`` branch.
    """
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3TwoTimeEmbedder,
        _build_endpoint_embedder,
    )

    base = _real_embedder()
    before = [name for name, _ in base.named_parameters()]
    assert "proj_in.weight" in before

    holder = _Holder(base)
    embedder = MiniMaxH3TwoTimeEmbedder.wrap(
        holder, gate=_GATE, build_endpoint=lambda emb: _build_endpoint_embedder(_arch(), emb)
    )

    after = [name for name, _ in embedder.named_parameters()]
    # Released paths are unchanged; only the endpoint branch is new.
    assert "proj_in.weight" in after
    assert "proj_out.weight" in after
    assert not any(name.startswith("base.") for name in after)
    assert any(name.startswith("endpoint.proj_in") for name in after)


@pytest.mark.cpu
def test_real_two_time_dispatch_and_missing_endpoint_guard() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
        MiniMaxH3TwoTimeEmbedder,
        _build_endpoint_embedder,
    )

    base = _real_embedder()
    holder = _Holder(base)
    embedder = MiniMaxH3TwoTimeEmbedder.wrap(
        holder, gate=_GATE, build_endpoint=lambda emb: _build_endpoint_embedder(_arch(), emb)
    )

    t = torch.tensor([0.2, 0.5])
    r = torch.tensor([0.3, 0.6])
    out = MiniMaxH3DiTModel._embed_timesteps(holder, t, r)

    expected = base(t) + _GATE * (embedder.endpoint(r) - base(t))
    torch.testing.assert_close(out, expected)
    assert embedder._endpoint_timesteps is None

    with pytest.raises(RuntimeError, match="endpoint timesteps"):
        MiniMaxH3DiTModel._embed_timesteps(holder, t, None)


# --- baked-partition wiring -------------------------------------------------
#
# A baked HyperFlow partition ships `time_embedder.endpoint.*` tensors, so the wrapper
# has to exist before the weight stream. Both failure directions are silent without a
# guard: no wrapper leaves the tensors unloaded (native path only warns), and no tensors
# leaves the endpoint randomly initialised. Both produce plausible, wrong output.


class _DiTHolder(torch.nn.Module):
    """Just enough of `MiniMaxH3DiTModel` for the load hooks."""

    def __init__(self, embedder: torch.nn.Module) -> None:
        super().__init__()
        self.time_embedder = embedder
        self.arch = _arch()
        self._loaded_pruned_buffers = None


def _wrapper_holder(*, copy_released: bool):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3TwoTimeEmbedder,
        _build_endpoint_embedder,
    )

    base = _real_embedder()
    holder = _DiTHolder(base)
    wrapper = MiniMaxH3TwoTimeEmbedder.wrap(
        holder,
        gate=_GATE,
        build_endpoint=lambda emb: _build_endpoint_embedder(_arch(), emb, copy_released=copy_released),
    )
    return holder, base, wrapper


@pytest.mark.cpu
def test_fp32_table_covers_the_endpoint_branch() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MINIMAX_H3_FP32_PARAM_NAMES,
    )

    for name in (
        "time_embedder.endpoint.proj_in.weight",
        "time_embedder.endpoint.proj_in.bias",
        "time_embedder.endpoint.proj_out.weight",
        "time_embedder.endpoint.proj_out.bias",
    ):
        assert name in MINIMAX_H3_FP32_PARAM_NAMES


@pytest.mark.cpu
def test_copy_released_false_skips_the_snapshot() -> None:
    holder, base, wrapper = _wrapper_holder(copy_released=False)

    # Nothing was copied, so the endpoint cannot match the (already perturbed) base.
    assert not all(torch.equal(a, b) for a, b in zip(base.parameters(), wrapper.endpoint.parameters()))


@pytest.mark.cpu
def test_endpoint_tensor_without_a_wrapper_is_an_error_not_a_warning() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    holder = _DiTHolder(_real_embedder())  # plain embedder: no endpoint module
    holder._diffusers_weights = False

    with pytest.raises(ValueError, match="no endpoint module"):
        MiniMaxH3DiTModel.load_weights(holder, [("time_embedder.endpoint.proj_in.weight", torch.zeros(12, 6))])


@pytest.mark.cpu
def test_baked_partition_must_actually_deliver_the_endpoint_tensors() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    holder, _, _ = _wrapper_holder(copy_released=False)
    holder._two_time_endpoint_from_checkpoint = True
    # load_weights ran but only reported the base embedder.
    holder._loaded_param_names = {"time_embedder.proj_in.weight", "time_embedder.proj_out.weight"}

    with pytest.raises(ValueError, match="endpoint branch was never loaded"):
        MiniMaxH3DiTModel.post_load_weights(holder)


@pytest.mark.cpu
def test_baked_partition_passes_when_the_endpoint_tensors_arrive() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    holder, _, _ = _wrapper_holder(copy_released=False)
    holder._two_time_endpoint_from_checkpoint = True
    holder._loaded_param_names = {
        "time_embedder.proj_in.weight",
        "time_embedder.proj_out.weight",
        "time_embedder.endpoint.proj_in.weight",
        "time_embedder.endpoint.proj_out.weight",
    }

    MiniMaxH3DiTModel.post_load_weights(holder)  # must not raise


@pytest.mark.cpu
def test_runtime_adapter_path_does_not_demand_checkpoint_tensors() -> None:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    holder, _, _ = _wrapper_holder(copy_released=True)
    holder._two_time_endpoint_from_checkpoint = False
    holder._loaded_param_names = {"time_embedder.proj_in.weight"}

    MiniMaxH3DiTModel.post_load_weights(holder)  # must not raise
