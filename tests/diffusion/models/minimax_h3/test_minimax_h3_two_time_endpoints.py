# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Per-row ``(t, r)`` pairing for HyperFlow two-time conditioning.

The blend in the embedder is the easy half. This half decides *which* endpoint each
packed row sees, and the rules are asymmetric on purpose:

* generated video/audio rows advance toward the step endpoint ``r_i = 1 - sigma_{i+1}``;
* pinned rows -- keyframe anchors, reference clips, audio references -- keep ``r == t``
  because they have nowhere to move;
* a locked audio stream is held clean, so its interval is the point ``1.0``;
* rows carrying their own timestep (timeline guides) are refused, not guessed.

De-duplication is the sharp edge: it has to key on the whole ``(t, r)`` pair. Keying on
``t`` alone would merge two rows aiming at different endpoints and hand half of them the
wrong interval -- with a correct shape, so nothing downstream would fail.
"""

import types
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
    MiniMaxH3DenoiseBranch,
    minimax_h3_dedup_time_pairs,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_SEQ_LEN = 6
_ROW_WIDTH = 4


def _branch(*, locked_audio_rows: torch.Tensor | None = None) -> SimpleNamespace:
    """Layout: 4 video rows (row 0 pinned as an anchor) + 2 audio rows (row 5 pinned)."""

    return SimpleNamespace(
        seq_len=_SEQ_LEN,
        device=torch.device("cpu"),
        img_pos_dev=torch.tensor([0, 1, 2, 3]),
        update_mask_dev=torch.tensor([False, True, True, True]),
        audio_pos_dev=torch.tensor([4, 5]),
        audio_update_mask_dev=torch.tensor([True, False]),
        locked_audio_rows=locked_audio_rows,
    )


def _fill(branch: SimpleNamespace, **endpoint_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    timesteps = torch.empty(_SEQ_LEN, dtype=torch.float32)
    MiniMaxH3DenoiseBranch.fill_timesteps(
        branch,
        timesteps,
        t_video=0.2,
        t_audio=0.5,
        imgvid_cond_timestep=0.999,
        audio_ref_cond_timestep=0.998,
    )
    endpoints = torch.empty_like(timesteps)
    MiniMaxH3DenoiseBranch.fill_endpoints(
        branch,
        endpoints,
        timesteps,
        r_video=0.3,
        r_audio=0.6,
        **endpoint_kwargs,
    )
    return timesteps, endpoints


@pytest.mark.cpu
def test_generated_rows_advance_to_the_step_endpoint() -> None:
    timesteps, endpoints = _fill(_branch())

    torch.testing.assert_close(timesteps, torch.tensor([0.999, 0.2, 0.2, 0.2, 0.5, 0.998]))
    torch.testing.assert_close(endpoints, torch.tensor([0.999, 0.3, 0.3, 0.3, 0.6, 0.998]))


@pytest.mark.cpu
def test_pinned_rows_keep_endpoint_equal_to_timestep() -> None:
    timesteps, endpoints = _fill(_branch())

    # Anchor (row 0), audio reference (row 5): interval collapses to a point.
    for row in (0, 5):
        assert endpoints[row].item() == pytest.approx(timesteps[row].item())


@pytest.mark.cpu
def test_locked_audio_holds_the_clean_endpoint() -> None:
    _, endpoints = _fill(_branch(locked_audio_rows=torch.zeros(1, _ROW_WIDTH)))

    assert endpoints[4].item() == pytest.approx(1.0)


# --- edit rows (latent edits / timeline guides) -----------------------------
#
# The edit path builds an edit row as `t_row = clamp(1 - mask * sigma, max=cond)`, so its
# effective noise level is `mask * sigma`. The interval-consistent endpoint applies the
# same mask to the NEXT sigma, with the same clamp. These tests pin all three regimes.

_SIGMA, _SIGMA_NEXT, _COND = 0.5, 0.35, 0.9  # sigma_ratio = 0.7


def _fill_edit(
    branch,
    *,
    video_target_timesteps=None,
    audio_target_timesteps=None,
    sigma_ratio=_SIGMA_NEXT / _SIGMA,
):
    timesteps = torch.empty(_SEQ_LEN, dtype=torch.float32)
    MiniMaxH3DenoiseBranch.fill_timesteps(
        branch,
        timesteps,
        t_video=1.0 - _SIGMA,
        t_audio=0.5,
        imgvid_cond_timestep=_COND,
        audio_ref_cond_timestep=0.998,
    )
    if video_target_timesteps is not None:
        timesteps[branch.img_pos_dev[branch.update_mask_dev]] = video_target_timesteps
    if audio_target_timesteps is not None:
        timesteps[branch.audio_pos_dev[branch.audio_update_mask_dev]] = audio_target_timesteps
    endpoints = torch.empty_like(timesteps)
    MiniMaxH3DenoiseBranch.fill_endpoints(
        branch,
        endpoints,
        timesteps,
        r_video=1.0 - _SIGMA_NEXT,
        r_audio=0.6,
        video_target_timesteps=video_target_timesteps,
        audio_target_timesteps=audio_target_timesteps,
        sigma_ratio=sigma_ratio,
        video_cond_timestep=_COND,
        audio_cond_timestep=0.998,
    )
    return timesteps, endpoints


@pytest.mark.cpu
def test_fully_regenerated_edit_row_matches_the_batch_endpoint() -> None:
    # mask == 1 -> t_row == 1 - sigma, and the endpoint must be the ordinary r_video.
    branch = _branch()
    row_t = torch.full((3,), 1.0 - _SIGMA)

    timesteps, endpoints = _fill_edit(branch, video_target_timesteps=row_t)

    for row in (1, 2, 3):  # rows 1..3 are the generated video rows
        assert timesteps[row].item() == pytest.approx(1.0 - _SIGMA)
        assert endpoints[row].item() == pytest.approx(1.0 - _SIGMA_NEXT)


@pytest.mark.cpu
def test_edit_row_clamped_at_cond_collapses_exactly() -> None:
    # mask == 0 -> t_row clamps to cond; the endpoint must clamp to cond too, i.e. r == t.
    branch = _branch()
    row_t = torch.full((3,), _COND)

    timesteps, endpoints = _fill_edit(branch, video_target_timesteps=row_t)

    for row in (1, 2, 3):
        assert endpoints[row].item() == timesteps[row].item() == pytest.approx(_COND)


@pytest.mark.cpu
def test_partially_edited_row_gets_the_proportional_endpoint() -> None:
    # mask == 0.5 -> effective sigma row = 0.5 * sigma; endpoint uses 0.5 * sigma_next.
    branch = _branch()
    mask = 0.5
    row_t = torch.full((3,), 1.0 - mask * _SIGMA)

    _, endpoints = _fill_edit(branch, video_target_timesteps=row_t)

    expected = 1.0 - mask * _SIGMA_NEXT
    for row in (1, 2, 3):
        assert endpoints[row].item() == pytest.approx(expected)
    # Strictly between the batch endpoint and clean: the row started cleaner than the batch.
    assert 1.0 - _SIGMA_NEXT < expected < _COND


@pytest.mark.cpu
def test_audio_edit_rows_use_their_own_conditioning_timestep() -> None:
    branch = _branch()
    row_t = torch.full((1,), 0.998)  # clamped at the audio reference timestep

    timesteps, endpoints = _fill_edit(branch, audio_target_timesteps=row_t)

    assert endpoints[4].item() == timesteps[4].item() == pytest.approx(0.998)


@pytest.mark.cpu
def test_edit_rows_without_the_ratio_are_refused() -> None:
    branch = _branch()

    with pytest.raises(ValueError, match="sigma_ratio"):
        _fill_edit(branch, video_target_timesteps=torch.full((3,), 0.5), sigma_ratio=None)


@pytest.mark.cpu
def test_dedup_keeps_rows_with_equal_t_but_different_endpoints_apart() -> None:
    # Two rows, identical t, different r: one interval each, never merged.
    timesteps = torch.tensor([0.5, 0.5, 0.2])
    endpoints = torch.tensor([0.4, 0.1, 0.2])

    unique_t, unique_r, inverse = minimax_h3_dedup_time_pairs(timesteps, endpoints)

    assert unique_t.numel() == 3
    torch.testing.assert_close(unique_t, torch.tensor([0.2, 0.5, 0.5]))
    torch.testing.assert_close(unique_r, torch.tensor([0.2, 0.1, 0.4]))
    torch.testing.assert_close(unique_t[inverse], timesteps)
    torch.testing.assert_close(unique_r[inverse], endpoints)


@pytest.mark.cpu
def test_dedup_matches_single_time_result_when_every_interval_collapses() -> None:
    # r == t everywhere: pair de-duplication must agree with plain t de-duplication,
    # ordering included, so the released path stays bit-for-bit.
    timesteps = torch.tensor([0.9, 0.2, 0.9, 0.5, 0.2])

    unique_t, unique_r, inverse = minimax_h3_dedup_time_pairs(timesteps, timesteps.clone())
    expected_t, expected_inverse = torch.unique(timesteps, sorted=True, return_inverse=True)

    torch.testing.assert_close(unique_t, expected_t)
    torch.testing.assert_close(unique_r, expected_t)
    torch.testing.assert_close(inverse, expected_inverse)


@pytest.mark.cpu
def test_dedup_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="must match"):
        minimax_h3_dedup_time_pairs(torch.zeros(3), torch.zeros(2))


def _forward_kwargs_branch() -> SimpleNamespace:
    branch = _branch()
    branch.static_kwargs = {}
    branch.x_base = torch.zeros(1, _SEQ_LEN, _ROW_WIDTH)
    branch.audio_x_base = torch.zeros(1, _SEQ_LEN, _ROW_WIDTH)
    # `forward_kwargs` dispatches to these through `self`, so the stub needs them bound.
    branch.fill_timesteps = types.MethodType(MiniMaxH3DenoiseBranch.fill_timesteps, branch)
    branch.fill_endpoints = types.MethodType(MiniMaxH3DenoiseBranch.fill_endpoints, branch)
    return branch


def _kwargs(branch: SimpleNamespace, endpoint_pair):
    return MiniMaxH3DenoiseBranch.forward_kwargs(
        branch,
        video_rows=torch.zeros(4, _ROW_WIDTH),
        audio_rows=torch.zeros(2, _ROW_WIDTH),
        t_video=0.2,
        t_audio=0.5,
        imgvid_cond_timestep=0.999,
        audio_ref_cond_timestep=0.998,
        endpoint_pair=endpoint_pair,
    )


@pytest.mark.cpu
def test_forward_kwargs_without_two_time_omits_endpoints() -> None:
    kwargs = _kwargs(_forward_kwargs_branch(), None)
    expected_t, expected_inverse = torch.unique(
        torch.tensor([0.999, 0.2, 0.2, 0.2, 0.5, 0.998]), sorted=True, return_inverse=True
    )

    assert "endpoint_timesteps" not in kwargs
    torch.testing.assert_close(kwargs["unique_timesteps"], expected_t)
    torch.testing.assert_close(kwargs["inverse_indices"], expected_inverse)


@pytest.mark.cpu
def test_forward_kwargs_with_two_time_emits_matching_pair_banks() -> None:
    kwargs = _kwargs(_forward_kwargs_branch(), (0.3, 0.6))

    unique_t = kwargs["unique_timesteps"]
    endpoints = kwargs["endpoint_timesteps"]
    assert endpoints.shape == unique_t.shape
    # Sorted lexicographically by (t, r): 0.2/0.3, 0.5/0.6, 0.998/0.998, 0.999/0.999
    torch.testing.assert_close(unique_t, torch.tensor([0.2, 0.5, 0.998, 0.999]))
    torch.testing.assert_close(endpoints, torch.tensor([0.3, 0.6, 0.998, 0.999]))
