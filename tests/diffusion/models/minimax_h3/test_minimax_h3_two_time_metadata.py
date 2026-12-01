# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Partition metadata contract for HyperFlow two-time conditioning.

The gate belongs to the adapter, not to the request: it ships in ``model_index.json``
under ``_minimax_h3.two_time`` and is never inferred. These tests pin the reader's
failure modes, because a silently-defaulted gate would change every output while leaving
the pipeline looking healthy.
"""

import ast
import math

import pytest

from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _read_two_time_gate
from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

# The grid the published 8-step adapter was distilled on (9 points, 8 evaluations).
_SCHEDULE = DMD2SigmaSchedule.from_positions(
    [1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0]
)


@pytest.mark.cpu
def test_absent_block_means_single_time() -> None:
    assert _read_two_time_gate({}, None) is None
    assert _read_two_time_gate({"partition": "fl2va"}, _SCHEDULE) is None


@pytest.mark.cpu
def test_gate_is_read_from_metadata() -> None:
    gate = _read_two_time_gate({"two_time": {"gate": 0.25}}, _SCHEDULE)

    assert gate == pytest.approx(0.25)
    assert isinstance(gate, float)


@pytest.mark.cpu
def test_interval_adapter_without_a_pinned_schedule_is_refused() -> None:
    with pytest.raises(ValueError, match="base_schedule"):
        _read_two_time_gate({"two_time": {"gate": 0.25}}, None)


@pytest.mark.cpu
def test_block_must_be_an_object() -> None:
    with pytest.raises(ValueError, match="must be an object"):
        _read_two_time_gate({"two_time": [0.25]}, _SCHEDULE)


@pytest.mark.cpu
def test_gate_is_required() -> None:
    with pytest.raises(ValueError, match="must declare `gate`"):
        _read_two_time_gate({"two_time": {}}, _SCHEDULE)


@pytest.mark.cpu
def test_gate_must_be_numeric() -> None:
    with pytest.raises(ValueError, match="must be numeric"):
        _read_two_time_gate({"two_time": {"gate": "strong"}}, _SCHEDULE)


@pytest.mark.cpu
@pytest.mark.parametrize("gate", [math.nan, math.inf, -math.inf])
def test_gate_must_be_finite(gate: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        _read_two_time_gate({"two_time": {"gate": gate}}, _SCHEDULE)


# --- AdaLN sidecar must be off whenever two-time is on ----------------------


class _Config:
    def __init__(self, cache_config):
        self.cache_config = cache_config


@pytest.mark.cpu
def test_two_time_disables_the_adaln_cache() -> None:
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
        _disable_adaln_cache_for_two_time,
    )

    config = _Config({"minimax_h3_adaln_cache": True})
    assert _disable_adaln_cache_for_two_time(config, {"fl2va": 0.25, "ref2va": None}) is True
    assert config.cache_config["minimax_h3_adaln_cache"] is False


@pytest.mark.cpu
def test_single_time_leaves_the_adaln_cache_alone() -> None:
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
        _disable_adaln_cache_for_two_time,
    )

    config = _Config({"minimax_h3_adaln_cache": True})
    assert _disable_adaln_cache_for_two_time(config, {"fl2va": None, "ref2va": None}) is False
    assert config.cache_config["minimax_h3_adaln_cache"] is True


@pytest.mark.cpu
def test_adaln_disable_works_on_an_attribute_style_config() -> None:
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
        _disable_adaln_cache_for_two_time,
    )

    config = _Config(SimpleNamespace(minimax_h3_adaln_cache=True))
    assert _disable_adaln_cache_for_two_time(config, {"fl2va": 0.25}) is True
    assert config.cache_config.minimax_h3_adaln_cache is False


def _pipeline_init() -> ast.FunctionDef:
    """``MiniMaxH3Pipeline.__init__`` as an AST node."""
    import inspect

    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3

    tree = ast.parse(inspect.getsource(pipeline_minimax_h3))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Pipeline":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return item
    raise AssertionError("MiniMaxH3Pipeline.__init__ not found")


@pytest.mark.cpu
def test_construction_applies_the_two_time_adaln_policy_before_building_the_dit() -> None:
    """The AdaLN policy must be *invoked*, and before the DiT that reads the cache config.

    ``_disable_adaln_cache_for_two_time`` was once defined and never called: the helper's
    own tests stayed green, construction stayed green, and the failure only appeared on a
    two-time partition's first forward. Building the real pipeline here would need 62 GB of
    weights, so this pins the two structural facts that make the call effective:

    * ``__init__`` passes it the resolved per-partition gates -- a hard-coded gate, or a
      call that ignores them, would disable the cache for the wrong partitions;
    * the call precedes ``self.transformer = ...``, which is what reads ``cache_config``.
      Disabling after that point would be a silent no-op.
    """
    init = _pipeline_init()
    calls = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_disable_adaln_cache_for_two_time"
    ]
    assert len(calls) == 1, f"expected exactly one AdaLN policy call in __init__, got {len(calls)}"
    assert any(isinstance(arg, ast.Attribute) and arg.attr == "_two_time_gate_by_partition" for arg in calls[0].args), (
        "__init__ must pass self._two_time_gate_by_partition to the policy"
    )

    dit_lines = [
        node.lineno
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "transformer" for target in node.targets)
    ]
    assert dit_lines, "MiniMaxH3Pipeline.__init__ no longer assigns self.transformer"
    assert calls[0].lineno < min(dit_lines), (
        f"the AdaLN policy (line {calls[0].lineno}) must run before the DiT is built "
        f"(line {min(dit_lines)}); afterwards it would be a no-op"
    )
