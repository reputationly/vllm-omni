# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Two-time (t, r) conditioning contract for the HyperFlow MiniMax-H3 adapter.

The blend itself is one line, but three invariants around it are load-bearing and are
what these tests pin down:

* a forward with no endpoint must fail instead of silently emitting single-time
  output -- wrong-but-plausible output is the expensive failure mode here;
* the endpoint count must match the *de-duplicated* timestep count, because the DiT
  forward embeds ``unique_timesteps`` rather than per-row timesteps;
* ``wrap`` snapshots the released embedder, so it has to run after the base weights
  load and before any adapter delta is applied.
"""

import copy
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    _FORWARD_SUPPORTED_KWARGS,
    MiniMaxH3DiTModel,
    MiniMaxH3TwoTimeEmbedder,
    minimax_h3_time_projection,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_GATE = 0.25


class _StubEmbedder(torch.nn.Module):
    """Cheap stand-in for ``MiniMaxH3TimeEmbedder`` with the same call contract.

    Takes raw 1-D timesteps, builds a small sinusoid, and applies ``proj_in`` ->
    SiLU -> ``proj_out``, returning float32. Keeps the CPU tests free of the
    tensor-parallel layers the real embedder is built from.
    """

    def __init__(self, out_dim: int = 8, hidden: int = 16) -> None:
        super().__init__()
        self.adaln_rank: int | None = None
        self.proj_in = torch.nn.Linear(4, hidden, bias=True)
        self.proj_out = torch.nn.Linear(hidden, out_dim, bias=True)
        self.frequency_embedding_size = 4

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Reuse the production projection: the wrapper now runs this arithmetic over the
        # adopted projections, so a hand-rolled sinusoid here would silently diverge.
        return minimax_h3_time_projection(self.proj_in, self.proj_out, self.frequency_embedding_size, t.flatten())


class _StubTransformer(torch.nn.Module):
    def __init__(self, embedder: torch.nn.Module) -> None:
        super().__init__()
        self.time_embedder = embedder


def _pair(out_dim: int = 8) -> tuple[_StubEmbedder, _StubEmbedder]:
    """Base plus a copy whose projections differ, so a mix-up cannot pass unnoticed."""

    base = _StubEmbedder(out_dim=out_dim)
    endpoint = copy.deepcopy(base)
    with torch.no_grad():
        endpoint.proj_out.weight.add_(0.5)
        endpoint.proj_in.weight.add_(-0.25)
    return base, endpoint


def _timesteps() -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.tensor([1.0, 0.6, 0.0], dtype=torch.float32)
    r = torch.tensor([0.9315, 0.3, 0.0], dtype=torch.float32)
    return t, r


@pytest.mark.cpu
def test_blends_base_and_endpoint_with_gate() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    t, r = _timesteps()

    with embedder.endpoint_context(r):
        out = embedder(t)

    t_emb = base(t)
    r_emb = endpoint(r)
    torch.testing.assert_close(out, t_emb + _GATE * (r_emb - t_emb))
    # gate 0.25 is interior: the result must be neither branch.
    assert not torch.allclose(out, t_emb)
    assert not torch.allclose(out, r_emb)


@pytest.mark.cpu
def test_gate_bounds_reproduce_each_branch() -> None:
    base, endpoint = _pair()
    t, r = _timesteps()

    at_zero = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=0.0)
    with at_zero.endpoint_context(r):
        torch.testing.assert_close(at_zero(t), base(t))

    at_one = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=1.0)
    with at_one.endpoint_context(r):
        torch.testing.assert_close(at_one(t), endpoint(r))


@pytest.mark.cpu
def test_missing_endpoint_raises_instead_of_degrading_to_single_time() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    t, _ = _timesteps()

    with pytest.raises(RuntimeError, match="endpoint timesteps"):
        embedder(t)


@pytest.mark.cpu
def test_endpoint_count_must_match_distinct_timesteps() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    t, _ = _timesteps()

    with pytest.raises(ValueError, match="endpoints"):
        with embedder.endpoint_context(torch.tensor([0.5, 0.25], dtype=torch.float32)):
            embedder(t)


@pytest.mark.cpu
def test_endpoint_and_timesteps_are_flattened() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    t, r = _timesteps()

    with embedder.endpoint_context(r.reshape(-1, 1)):
        columnar = embedder(t.reshape(-1, 1))

    with embedder.endpoint_context(r):
        flat = embedder(t)

    torch.testing.assert_close(columnar, flat)


@pytest.mark.cpu
def test_passthrough_returns_the_released_embedder_without_an_endpoint() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    embedder.passthrough = True
    t, r = _timesteps()

    # No endpoint_context at all: passthrough must not demand one.
    torch.testing.assert_close(embedder(t), base(t))
    with embedder.endpoint_context(r):
        torch.testing.assert_close(embedder(t), base(t))


@pytest.mark.cpu
def test_endpoint_context_clears_on_exception() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    _, r = _timesteps()

    with pytest.raises(RuntimeError, match="boom"):
        with embedder.endpoint_context(r):
            raise RuntimeError("boom")

    assert embedder._endpoint_timesteps is None


@pytest.mark.cpu
def test_wrap_is_idempotent_and_snapshots_the_base() -> None:
    base, _ = _pair()
    transformer = _StubTransformer(base)

    # Plain nn.Module stubs deep-copy fine; the real embedder needs
    # _build_endpoint_embedder (vLLM parameters override __deepcopy__ incompatibly).
    first = MiniMaxH3TwoTimeEmbedder.wrap(transformer, gate=_GATE, build_endpoint=copy.deepcopy)
    second = MiniMaxH3TwoTimeEmbedder.wrap(transformer, gate=_GATE, build_endpoint=copy.deepcopy)

    assert first is second
    assert transformer.time_embedder is first
    assert first.proj_in is base.proj_in
    assert first.endpoint is not base

    # The endpoint is a snapshot: mutating the base afterwards must not move it.
    with torch.no_grad():
        base.proj_out.weight.add_(3.0)
    assert not torch.allclose(first.proj_out.weight, first.endpoint.proj_out.weight)


@pytest.mark.cpu
def test_wrapper_keeps_projection_paths_addressable() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)

    # pipeline_minimax_h3 reaches these directly for the AdaLN sidecar setup.
    assert embedder.proj_in is base.proj_in
    assert embedder.proj_out is base.proj_out
    assert embedder.adaln_rank is None


@pytest.mark.cpu
def test_adaln_pruned_embedder_is_refused() -> None:
    base, endpoint = _pair()
    base.adaln_rank = 8

    with pytest.raises(ValueError, match="AdaLN-pruned"):
        MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)


@pytest.mark.cpu
@pytest.mark.parametrize("gate", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_gate_is_refused(gate: float) -> None:
    base, endpoint = _pair()

    with pytest.raises(ValueError, match="gate must be finite"):
        MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=gate)


# --- forward plumbing -------------------------------------------------------
#
# `_embed_timesteps` only touches `self.time_embedder`, so it is exercised unbound
# against a stub holder instead of building a full DiT (which needs tensor-parallel
# layers and a distributed context).


@pytest.mark.cpu
def test_forward_kwarg_contract_admits_endpoint_timesteps() -> None:
    # The forward rejects any kwarg outside this set before doing tensor work, so a
    # missing entry would surface as a TypeError rather than a wrong result.
    assert "endpoint_timesteps" in _FORWARD_SUPPORTED_KWARGS


@pytest.mark.cpu
def test_embed_timesteps_rejects_endpoints_for_a_single_time_checkpoint() -> None:
    base, _ = _pair()
    holder = SimpleNamespace(time_embedder=base)
    t, r = _timesteps()

    with pytest.raises(ValueError, match="single-time embedder"):
        MiniMaxH3DiTModel._embed_timesteps(holder, t, r)


@pytest.mark.cpu
def test_embed_timesteps_delegates_to_both_branches_and_clears_the_context() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    holder = SimpleNamespace(time_embedder=embedder)
    t, r = _timesteps()

    out = MiniMaxH3DiTModel._embed_timesteps(holder, t, r)

    torch.testing.assert_close(out, base(t) + _GATE * (endpoint(r) - base(t)))
    assert embedder._endpoint_timesteps is None


@pytest.mark.cpu
def test_embed_timesteps_without_endpoints_propagates_the_embedder_error() -> None:
    base, endpoint = _pair()
    embedder = MiniMaxH3TwoTimeEmbedder(base, endpoint, gate=_GATE)
    holder = SimpleNamespace(time_embedder=embedder)
    t, _ = _timesteps()

    with pytest.raises(RuntimeError, match="endpoint timesteps"):
        MiniMaxH3DiTModel._embed_timesteps(holder, t, None)


@pytest.mark.cpu
def test_forward_refuses_two_time_conditioning_with_an_adaln_cache() -> None:
    # The cache is keyed on timestep alone; serving (t, r) from it would produce a
    # correctly-shaped but wrong modulation, so the guard has to fire before any
    # tensor work. Only the kwargs read before the guard are supplied.
    # `adaln_cache` is always an object on a real DiT; only an *active* one is a problem.
    holder = SimpleNamespace(adaln_cache=SimpleNamespace(max_bytes=256 * 1024**2, offload_weights=False))
    kwargs = {
        "x": object(),
        "audio_x": object(),
        "img_position_ids": object(),
        "unique_timesteps": torch.tensor([1.0]),
        "endpoint_timesteps": torch.tensor([0.9]),
    }

    with pytest.raises(ValueError, match="AdaLN cache"):
        MiniMaxH3DiTModel.forward(holder, **kwargs)


@pytest.mark.cpu
def test_embed_timesteps_leaves_the_released_single_time_path_untouched() -> None:
    # Regression red line: a checkpoint without two-time conditioning must keep the
    # exact single-time embedding, with no endpoint context installed at all.
    base, _ = _pair()
    holder = SimpleNamespace(time_embedder=base)
    t, _ = _timesteps()

    out = MiniMaxH3DiTModel._embed_timesteps(holder, t, None)

    torch.testing.assert_close(out, base(t))
