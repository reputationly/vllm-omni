# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Memory-bounded Realita output encoding."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import av
import numpy as np
import pytest

from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.sensenova_realita.pipeline_sensenova_realita import (
    _cleanup_streamed_frames,
    _encode_streamed_frames,
    _streaming_frames_path,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_realita_preencodes_worker_side_mp4_by_default() -> None:
    metadata = get_diffusion_model_metadata("SenseNovaRealitaPipeline")
    assert metadata.preencode_mp4_default_fps == 24.0


def test_streaming_frames_path_is_per_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    first = _streaming_frames_path("request-a")
    second = _streaming_frames_path("request-b")
    assert first == _streaming_frames_path("request-a")
    assert first != second
    assert Path(first).parent == tmp_path
    assert Path(first).name.endswith(".npy")


def test_cleanup_streamed_frames_removes_rank_tails(tmp_path: Path) -> None:
    frames_file = tmp_path / "frames.npy"
    frames_file.write_bytes(b"frames")
    tail = Path(f"{frames_file}.rank0.tail.pt")
    tail.write_bytes(b"tail")
    other = tmp_path / "keep.npy"
    other.write_bytes(b"keep")

    _cleanup_streamed_frames(str(frames_file))

    assert not frames_file.exists()
    assert not tail.exists()
    assert other.exists()


def test_encode_streamed_frames_produces_readable_mp4(tmp_path: Path) -> None:
    frames = np.arange(4 * 16 * 32 * 3, dtype=np.uint32).astype(np.uint8).reshape(4, 16, 32, 3)
    frames_file = tmp_path / "frames.npy"
    np.save(frames_file, frames)
    audio = np.zeros((8000, 2), dtype=np.float32)

    mp4 = _encode_streamed_frames(
        str(frames_file),
        audio,
        fps=8.0,
        audio_sample_rate=8000,
        chunk_frames=2,
    )

    with av.open(io.BytesIO(mp4)) as container:
        assert len(container.streams.video) == 1
        assert len(container.streams.audio) == 1
        decoded = list(container.decode(video=0))
    assert len(decoded) == 4
