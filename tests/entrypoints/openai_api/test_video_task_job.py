# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``_run_video_task_job``（``POST /v1/tasks/video/`` 的后台任务）对
``generate_video_bytes`` 返回值的处理。

上游把返回值改成了 ``EncodedVideoResult`` 数据类。解包形状对不上时不会当场报错，而是
**在 diffusion 跑完之后**才抛（原本是 ``too many values to unpack``，数据类那次是
``object of type 'EncodedVideoResult' has no len()``），任务被标成失败、整趟 GPU 白跑。
这里钉住：数据类（带/不带 ``video_metadata``）都能落盘并标成 COMPLETED，
以及喂进元组这种旧形状时会抛一个点名的 ``TypeError`` 而不是静默猜。
"""

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.protocol.audio_tasks import AudioTaskResponse, AudioTaskStatus
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.serving_video import EncodedVideoResult
from vllm_omni.entrypoints.openai.stores import AUDIO_TASK_STORE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeHandler:
    def __init__(self, result):
        self._result = result

    async def generate_video_bytes(self, request, reference_id, **_kwargs):
        del request, reference_id
        return self._result


@pytest.mark.parametrize(
    "result",
    [
        EncodedVideoResult(video_bytes=b"mp4-bytes", stage_durations={"diffusion": 1.0}, peak_memory_mb=0.0),
        EncodedVideoResult(
            video_bytes=b"mp4-bytes",
            stage_durations={"diffusion": 1.0},
            peak_memory_mb=0.0,
            video_metadata={"fps": 24},
        ),
    ],
    ids=["no-video-metadata", "with-video-metadata"],
)
def test_video_task_job_persists_output_for_both_result_shapes(tmp_path, result):
    task_id = f"video-task-{'meta' if result.video_metadata else 'plain'}"
    out = tmp_path / "out.mp4"

    async def run():
        await AUDIO_TASK_STORE.upsert(task_id, AudioTaskResponse(task_id=task_id, status=AudioTaskStatus.PENDING))
        await api_server._run_video_task_job(
            _FakeHandler(result),
            VideoGenerationRequest(prompt="a cat stretching"),
            task_id,
            str(out),
            image_paths=[],
            video_paths=[],
            audio_paths=[],
            allowed_root=str(tmp_path),
            app_state=SimpleNamespace(server=None, engine_client=None),
        )
        return await AUDIO_TASK_STORE.get(task_id)

    job = asyncio.run(run())
    assert job is not None
    assert job.status is AudioTaskStatus.COMPLETED, job.error
    assert job.error is None
    assert out.read_bytes() == b"mp4-bytes"


class _FailingHandler:
    async def generate_video_bytes(self, request, reference_id, **_kwargs):
        del request, reference_id
        raise RuntimeError("engine exploded")


def _run_job(handler, tmp_path, task_id, **paths):
    out = tmp_path / "out.mp4"
    image_paths = paths.get("image_paths", [])
    video_paths = paths.get("video_paths", [])
    audio_paths = paths.get("audio_paths", [])

    async def run():
        await AUDIO_TASK_STORE.upsert(task_id, AudioTaskResponse(task_id=task_id, status=AudioTaskStatus.PENDING))
        await api_server._run_video_task_job(
            handler,
            VideoGenerationRequest(prompt="a cat stretching"),
            task_id,
            str(out),
            image_paths=image_paths,
            video_paths=video_paths,
            audio_paths=audio_paths,
            allowed_root=str(tmp_path),
            app_state=SimpleNamespace(server=None, engine_client=None),
        )
        return await AUDIO_TASK_STORE.get(task_id)

    return asyncio.run(run()), out


def _record_drops(monkeypatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_drop(paths):
        calls.append(list(paths))
        return len(calls[-1])

    monkeypatch.setattr(api_server, "drop_file_page_cache", fake_drop)
    return calls


def test_video_task_job_drops_page_cache_on_success(tmp_path, monkeypatch):
    from PIL import Image

    inp = tmp_path / "ref.png"
    Image.new("RGB", (8, 8)).save(inp)
    monkeypatch.setenv("VLLM_OMNI_DROP_REQUEST_FILE_CACHE", "1")
    calls = _record_drops(monkeypatch)

    job, out = _run_job(
        _FakeHandler(EncodedVideoResult(video_bytes=b"mp4-bytes", stage_durations={}, peak_memory_mb=0.0)),
        tmp_path,
        "video-task-drop-ok",
        image_paths=[str(inp)],
    )

    assert job.status is AudioTaskStatus.COMPLETED, job.error
    assert calls == [[str(inp), str(out)]]


def test_video_task_job_drops_page_cache_on_failure(tmp_path, monkeypatch):
    from PIL import Image

    inp = tmp_path / "ref.png"
    Image.new("RGB", (8, 8)).save(inp)
    monkeypatch.setenv("VLLM_OMNI_DROP_REQUEST_FILE_CACHE", "1")
    calls = _record_drops(monkeypatch)

    job, out = _run_job(_FailingHandler(), tmp_path, "video-task-drop-fail", image_paths=[str(inp)])

    assert job.status is AudioTaskStatus.FAILED
    assert calls == [[str(inp), str(out)]]


def test_video_task_job_no_drop_when_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_DROP_REQUEST_FILE_CACHE", raising=False)
    calls = _record_drops(monkeypatch)

    job, _ = _run_job(
        _FakeHandler(EncodedVideoResult(video_bytes=b"mp4-bytes", stage_durations={}, peak_memory_mb=0.0)),
        tmp_path,
        "video-task-drop-off",
    )

    assert job.status is AudioTaskStatus.COMPLETED, job.error
    assert calls == []
