# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Realita V1.0 RefA2V: one reference image, a driving speech track and per-segment motion prompts
-> a talking video whose audio track is the driving speech, generated in causal 17-frame chunks.

The streaming plan, K/V cache, scheduler, VAE codecs and request schedule follow the official runtime
(OpenSenseNova/SenseNova-Realita@a1441c2); the text encoder and the DiT are the native MiniMax-H3 modules.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.distributed as dist
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image
from torch import nn
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

from vllm_omni.diffusion import envs
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_world_group, init_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportImageInput
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder, normalize_video_codec_options
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.platforms import current_omni_platform
from vllm_omni.transformers_utils.repo_utils import hf_api

from .inputs import (
    FRAMES_PER_CHUNK,
    TAIL_FRAMES,
    audio_target_frames,
    build_segment_schedule,
    load_audio,
    prepare_reference_image,
)
from .kv_cache import KVCache
from .packing import (
    FPS,
    PIXEL_MEAN,
    PIXEL_STD,
    ImageReferenceGeometry,
    PackedSequence,
    audio_latent_num_frames,
    build_image_presentation,
    build_row_timesteps,
    patchify_video_latents,
    video_latent_num_frames,
)
from .policy import AttentionConfig
from .scheduler import H3Sigma, H3State, RenoiseScheduler
from .streaming import GLOBAL_KEY, REFERENCE_KEY, CacheKey, StreamingPlan, build_streaming_plan, chunk_key, prompt_key
from .transformer import RealitaTransformer
from .vae import CausalAudioEncoder, VAEHandler

TRANSFORMER_SUBFOLDER = "transformer_realita"
CHECKPOINT_PATTERNS = [
    "modular_model_index.json",
    f"{TRANSFORMER_SUBFOLDER}/*",
    "text_encoder/*",
    "tokenizer/*",
    "processor/*",
    "vae/*",
    "audio_vae/*",
]
AUDIO_SAMPLE_RATE = 32000
REFERENCE_NOISE_AUGMENTATION = 0.999
VIDEO_LATENT_CHANNELS = 24
AUDIO_LATENT_CHANNELS = 32
NUM_INFERENCE_STEPS = 4
VIDEO_FLOW_SHIFT = 5.0
AUDIO_FLOW_SHIFT = 3.0


def get_sensenova_realita_post_process_func(od_config: OmniDiffusionConfig) -> Callable[..., Any]:
    def post_process_func(output: Any) -> Any:
        """(video [1, 3, T, H, W] in [0, 1], waveform [S, 2], sample rate, fps) -> {video, audio, ...}."""
        if not (isinstance(output, tuple) and len(output) == 4):
            return output
        video, waveform, sample_rate, fps = output
        if video.dtype == torch.uint8:
            # Low-memory path: generate() already holds this in the [T, H, W, 3]
            # layout the formatter expects, so no 4x-sized float copy is made.
            frames = video[None].numpy()
        else:
            frames = video.permute(0, 2, 3, 4, 1).float().numpy()
        return {
            "video": frames,
            "audio": waveform,
            "audio_sample_rate": sample_rate,
            "fps": fps,
        }

    return post_process_func


def _streaming_frames_path(request_id: str) -> str:
    """Return the per-request memmap path shared by all local DiT ranks.

    The path is derived from the request id so that every rank computes the same
    name.  Realita's parallel VAE decode writes its assigned windows into this
    file; the primary rank then encodes the MP4 from the mmap without ever
    materialising the full float32 video in host memory.
    """
    digest = hashlib.sha1(request_id.encode("utf-8")).hexdigest()
    return os.path.join(tempfile.gettempdir(), f"vllm_omni_realita_{digest}.npy")


def _cleanup_streamed_frames(frames_file: str) -> None:
    """Remove the per-request frames memmap and any parallel-decode tail files."""
    path = Path(frames_file)
    for tail in path.parent.glob(f"{path.name}.rank*.tail.pt"):
        tail.unlink(missing_ok=True)
    path.unlink(missing_ok=True)


def _encode_streamed_frames(
    frames_file: str,
    audio_waveform: np.ndarray,
    *,
    fps: float = FPS,
    audio_sample_rate: int = AUDIO_SAMPLE_RATE,
    chunk_frames: int = 32,
    video_codec_options: dict[str, str] | None = None,
) -> bytes:
    """Encode the mmap-backed uint8 frames and waveform into MP4 bytes."""
    frames = np.load(frames_file, mmap_mode="r")
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"expected uint8 [T,H,W,3] frames, got {frames.shape} {frames.dtype}")
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")

    encoder = ChunkedMP4Encoder(
        width=int(frames.shape[2]),
        height=int(frames.shape[1]),
        fps=fps,
        audio_waveform=audio_waveform,
        audio_sample_rate=audio_sample_rate,
        max_pending=2,
        video_codec_options=video_codec_options,
    )
    try:
        for start in range(0, int(frames.shape[0]), chunk_frames):
            encoder.push(np.asarray(frames[start : start + chunk_frames]))
        return encoder.finish()
    except BaseException:
        encoder.abort()
        raise


@dataclass
class PreparedInput:
    prompt_embeds: torch.Tensor
    tag_blocks: tuple[torch.Tensor, ...]
    geometry: torch.Tensor
    references: list[ImageReferenceGeometry]
    clean_reference_video: torch.Tensor
    segment_starts: tuple[int, ...]
    num_frames: int
    target_audio: torch.Tensor


class _SingleRankEncoderGroup:
    """Lightweight encoder group for ``text_encoder_tp_size == 1`` (same shape as H3's)."""

    world_size: int = 1
    ranks: list[int] = [0]

    def __init__(self, rank: int) -> None:
        self.rank_in_group = 0 if rank == 0 else -1
        self.device_group = None


def _dit_rank_world() -> tuple[object | None, int, int]:
    if not dist.is_initialized():
        return None, 0, 1
    group = get_world_group().device_group
    return group, dist.get_rank(group), dist.get_world_size(group)


def _build_text_encoder_group(text_encoder_tp_size: int, rank: int) -> Any:
    """Tensor-parallel encoder group over the first ``text_encoder_tp_size`` DiT ranks.

    Mirrors ``MiniMaxH3Pipeline._build_text_encoder_group`` in this fork. Ranks outside
    the group still join ``new_group`` (so the collective completes) but get the stub.
    """
    if text_encoder_tp_size == 1:
        return _SingleRankEncoderGroup(rank=rank)
    ranks = list(range(text_encoder_tp_size))
    if rank >= text_encoder_tp_size:
        torch.distributed.new_group(ranks, backend=current_omni_platform.dist_backend)
        torch.distributed.new_group(ranks, backend="gloo")
        return _SingleRankEncoderGroup(rank=rank)
    return init_world_group(
        ranks=ranks,
        local_rank=envs.LOCAL_RANK,
        backend=current_omni_platform.dist_backend,
    )


class SenseNovaRealitaPipeline(nn.Module, SupportImageInput, SupportAudioInput):
    support_image_input: ClassVar[bool] = True
    support_audio_input: ClassVar[bool] = True

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        parallel = od_config.parallel_config
        # Fork: pure Ulysses sequence parallel is supported (it shards the row
        # sequence inside RealitaTransformer and all-to-all Q/K/V around its
        # streaming attention). Ring / allgather / CFG stay unsupported.
        ulysses_degree = int(getattr(parallel, "ulysses_degree", 1) or 1)
        sequence_parallel_size = int(getattr(parallel, "sequence_parallel_size", 1) or 1)
        if sequence_parallel_size != ulysses_degree:
            raise ValueError(
                "SenseNova-Realita supports pure Ulysses sequence parallel only "
                f"(sequence_parallel_size={sequence_parallel_size}, ulysses_degree={ulysses_degree})"
            )
        for name in ("ring_degree", "allgather_degree", "cfg_parallel_size"):
            if getattr(parallel, name, 1) != 1:
                raise ValueError(f"SenseNova-Realita does not support {name}={getattr(parallel, name)}")
        _, rank, dit_world = _dit_rank_world()
        self._dit_rank = rank
        self._dit_world = dit_world
        self.text_encoder_tp_size = int(getattr(parallel, "text_encoder_tp_size", 1) or 1)
        if self.text_encoder_tp_size < 1 or self.text_encoder_tp_size > dit_world:
            raise ValueError(f"text_encoder_tp_size must be in [1, {dit_world}], got {self.text_encoder_tp_size}")
        if self.text_encoder_tp_size != dit_world:
            # Every rank runs preprocess() (token ids and reference-image ops), so
            # the text encoder has to be loaded on every DiT rank.  Supporting a
            # smaller encoder group needs the H3 input fan-out + hidden broadcast
            # path, which this streaming pipeline has not implemented.
            raise ValueError(
                "SenseNova-Realita requires text_encoder_tp_size == dit_world "
                f"({dit_world}), got {self.text_encoder_tp_size}"
            )
        # Qwen3-VL has 64 attention heads and 8 KV heads.
        if 64 % self.text_encoder_tp_size or 8 % self.text_encoder_tp_size:
            raise ValueError(
                "text_encoder_tp_size must divide Qwen3-VL num_attention_heads (64) and "
                f"num_key_value_heads (8), got {self.text_encoder_tp_size}"
            )
        self.od_config = od_config
        self.device = get_local_device()
        self.attention = AttentionConfig()
        root = Path(od_config.model)
        if not root.is_dir():
            root = Path(
                hf_api().snapshot_download(
                    od_config.model, revision=od_config.revision, allow_patterns=CHECKPOINT_PATTERNS
                )
            )
        config = json.loads((root / TRANSFORMER_SUBFOLDER / "config.json").read_text(encoding="utf-8"))
        self.transformer = RealitaTransformer(od_config, config)
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(root), subfolder="tokenizer")
        self.processor = Qwen3VLProcessor.from_pretrained(str(root), subfolder="processor", tokenizer_type="qwen2")
        with torch.device("cpu"):
            self.text_encoder = MiniMaxH3Qwen3VLEncoder(
                str(root / "text_encoder"),
                device=self.device,
                load_model=rank < self.text_encoder_tp_size,
                encoder_group=_build_text_encoder_group(self.text_encoder_tp_size, rank),
            )
            # The fork H3 encoder loads its own shards (see MiniMaxH3Pipeline); its
            # weights are on CPU until we call load_to_device() for a request.
            self.text_encoder.eval().requires_grad_(False)
            # Not ``vae``: the ROCm worker swaps GroupNorm in ``pipeline.vae`` for AITER's, which the
            # official reference-image encoding does not use. Kept on CPU at construction because
            # the TP4 DiT + FP32 VAE (10.4 GB per rank) do not fit a 40 GB card together.
            self.codecs = VAEHandler(str(root), torch.device("cpu"))
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(root),
                subfolder=TRANSFORMER_SUBFOLDER,
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=False,
            ),
        ]

    def setup_compile(self) -> None:
        """Compile the custom Realita block loop when the runner is not in eager mode.

        The H3 backbone's usual regional-compile path targets ``MiniMaxH3DiTBlock.forward``,
        but Realita's streaming loop calls the block projections directly (it must interleave
        its K/V cache between attention and MLP). Compile the outer transformer call instead.
        """
        limit = int(os.environ.get("VLLM_OMNI_REALITA_COMPILE_RECOMPILE_LIMIT", "0") or 0)
        if limit:
            # The KVCache holds one dict per block; Dynamo guards on each block's dict
            # and exhausts its default 8-recompile budget inside the 50-block loop.
            torch._dynamo.config.recompile_limit = limit
            torch._dynamo.config.cache_size_limit = limit
            torch._dynamo.config.accumulated_recompile_limit = max(limit * 16, 256)
        self.transformer.forward = torch.compile(self.transformer.forward, dynamic=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        for prefix, group in groupby(weights, key=lambda item: item[0].partition(".")[0]):
            entries = ((name.partition(".")[2], tensor) for name, tensor in group)
            if prefix == "transformer":
                self.transformer.load_weights(entries)
            else:
                raise ValueError(f"Unknown SenseNova-Realita checkpoint source {prefix}")
        return None

    def _move_codecs(self, device: torch.device) -> None:
        self.codecs.vae.to(device)
        self.codecs.audio_vae.to(device)
        torch.accelerator.empty_cache()

    def _move_transformer(self, device: torch.device) -> None:
        # Calling .to(same_device) is a no-op for loaded params; the DiT's _apply
        # clears its derived AdaLN cache, which is exactly what a move requires.
        self.transformer.to(device)
        torch.accelerator.empty_cache()

    def _decode_video_parallel(self, video_chunks, prepared: PreparedInput, video_decoder, frames_file: str) -> int:
        """Decode the video's 7-latent windows across the TP ranks.

        All ranks used to decode every window themselves: the 768p full sample
        spends ~8-9 minutes there on a 40G A100. Each rank now owns a contiguous
        slice of windows and writes the final uint8 [T,H,W,3] frames straight
        into the shared .npy memmap. Only the 3 block boundaries need the
        previous window's 5-frame tail, exchanged through tiny files.
        """
        rank = self._dit_rank
        world = self._dit_world
        rows = torch.cat(video_chunks, dim=1)
        rows_per_frame = video_decoder.rows_per_frame
        window_rows = 7 * rows_per_frame
        stride_rows = 5 * rows_per_frame
        num_windows = (rows.shape[1] - window_rows) // stride_rows + 1
        if num_windows * 17 + 5 != prepared.num_frames:
            raise RuntimeError(f"window schedule yields {num_windows * 17 + 5} frames, expected {prepared.num_frames}")
        height = int(prepared.geometry[1]) * 16
        width = int(prepared.geometry[2]) * 16
        if rank == 0:
            created = np.lib.format.open_memmap(
                frames_file,
                mode="w+",
                dtype=np.uint8,
                shape=(prepared.num_frames, height, width, 3),
            )
            created.flush()
            del created
        dist.barrier()
        frames_mmap = np.load(frames_file, mmap_mode="r+")

        def to_uint8(frames: torch.Tensor) -> np.ndarray:
            return (frames.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 4, 1)[0].cpu().numpy()

        base, remainder = divmod(num_windows, world)
        start = rank * base + min(rank, remainder)
        end = start + base + (1 if rank < remainder else 0)
        pending_tail = None
        first_primary = None
        for window_index in range(start, end):
            window = rows[:, window_index * stride_rows : window_index * stride_rows + window_rows]
            decoded = video_decoder._decode_window(window)
            primary = decoded[:, :, 3:20]
            tail = decoded[:, :, 23:28]
            if window_index == start and start > 0:
                # Wait for the previous rank's final tail before blending this block's first window.
                first_primary = primary
            else:
                if pending_tail is not None:
                    primary = self.codecs.vae._blend(pending_tail, primary, 5, dim=-3)
                frames_mmap[window_index * 17 : window_index * 17 + 17] = to_uint8(
                    self.codecs.postprocess_video(primary)
                )
            pending_tail = tail
        tail_path = f"{frames_file}.rank{rank}.tail.pt"
        if pending_tail is not None:
            torch.save(pending_tail.detach().cpu(), tail_path)
        dist.barrier()
        if first_primary is not None:
            previous = torch.load(f"{frames_file}.rank{rank - 1}.tail.pt", map_location=self.device)
            primary = self.codecs.vae._blend(previous, first_primary, 5, dim=-3)
            frames_mmap[start * 17 : start * 17 + 17] = to_uint8(self.codecs.postprocess_video(primary))
        if end == num_windows and pending_tail is not None:
            frames_mmap[num_windows * 17 : num_windows * 17 + 5] = to_uint8(self.codecs.postprocess_video(pending_tail))
        frames_mmap.flush()
        dist.barrier()
        try:
            os.remove(tail_path)
        except FileNotFoundError:
            pass
        return num_windows * 17 + 5

    def _request(self, req: DiffusionRequestBatch) -> tuple[dict[str, Any], int, int]:
        """Mirror the official manifest reader: the segment schedule, cut to the driving audio."""
        entry = req.prompts[0] if req.prompts else None
        if not isinstance(entry, dict):
            raise OmniClientError("SenseNova-Realita needs a prompt dict with multi_modal_data")
        global_text = (entry.get("prompt") or "").strip()
        media = entry.get("multi_modal_data") or {}
        image, audio = media.get("image"), media.get("audio")
        if not global_text or image is None or not isinstance(audio, str | Path):
            raise OmniClientError(
                "SenseNova-Realita RefA2V needs a prompt, multi_modal_data['image'] and an audio file path"
            )
        params = req.sampling_params
        if params.num_outputs_per_prompt != 1:
            raise OmniClientError(
                f"SenseNova-Realita generates one video per prompt, got num_outputs_per_prompt="
                f"{params.num_outputs_per_prompt}"
            )
        height, width = params.height, params.width
        if not height or not width or height % 32 or width % 32:
            raise OmniClientError(f"height and width must be set and 32-aligned, got {height}x{width}")
        if params.resolved_frame_rate not in (None, FPS):
            raise OmniClientError(f"SenseNova-Realita generates video at {FPS} fps")
        extra = params.extra_args or {}
        segments = extra.get("segments")
        if not isinstance(segments, list) or not segments or not all(isinstance(s, dict) for s in segments):
            raise OmniClientError("extra_args['segments'] must list {end_frame, motion_text} objects")
        motion_prompts = [str(segment.get("motion_text") or "").strip() for segment in segments]
        if not all(motion_prompts):
            raise OmniClientError("every segment needs a nonempty motion_text")
        try:
            _, segment_starts, target_frames = build_segment_schedule(
                [segment.get("end_frame") for segment in segments], float(extra.get("source_fps", FPS))
            )
        except ValueError as error:
            raise OmniClientError(str(error)) from error

        target_audio = load_audio(Path(audio), AUDIO_SAMPLE_RATE)
        target_frames = min(target_frames, audio_target_frames(target_audio.shape[-1], AUDIO_SAMPLE_RATE))
        target_chunks = (target_frames - TAIL_FRAMES) // FRAMES_PER_CHUNK
        active = [start < target_chunks for start in segment_starts]
        segment_starts = [start for start, keep in zip(segment_starts, active) if keep]
        motion_prompts = [text for text, keep in zip(motion_prompts, active) if keep]

        if not isinstance(image, Image.Image):
            image = Image.open(image)
        reference = prepare_reference_image(image, width, height)
        batch = {
            "prompt": global_text,
            "motion_prompts": motion_prompts,
            "segment_starts": tuple(segment_starts),
            "num_frames": target_frames,
            "height": height,
            "width": width,
            "reference": reference,
            "audio": target_audio,
        }
        seed = params.seed if params.seed is not None else 42
        steps = params.num_inference_steps or NUM_INFERENCE_STEPS
        return batch, int(seed), int(steps)

    def _encode(
        self,
        token_ids: list[int],
        token_tags: list[int],
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds = self.text_encoder.encode_ids(
            torch.tensor(token_ids, dtype=torch.long), pixel_values=pixel_values, image_grid_thw=image_grid_thw
        )
        return embeds[None].to(self.device, torch.bfloat16), torch.tensor(token_tags, dtype=torch.long)

    def _encode_reference_prompt(self, prompt: str, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        vision = self.processor.image_processor(images=[image], return_tensors="pt")
        merge_size = self.processor.image_processor.merge_size**2
        counts = [int(grid.prod()) // merge_size for grid in vision["image_grid_thw"]]
        token_ids, token_tags = build_image_presentation(self.tokenizer, prompt, counts, 0)
        return self._encode(
            token_ids, token_tags, pixel_values=vision["pixel_values"], image_grid_thw=vision["image_grid_thw"]
        )

    def _encode_text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        return self._encode(token_ids, [1] * len(token_ids))

    @torch.no_grad()
    def _encode_reference_image(self, image: Image.Image) -> tuple[torch.Tensor, ImageReferenceGeometry]:
        video_vae = self.codecs.vae
        pixel_mean = torch.tensor(PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)
        latent_mean = torch.tensor(video_vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latent_std = torch.tensor(video_vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixels = torch.from_numpy(np.asarray(image).copy()).to(self.device)
        pixels = pixels.permute(2, 0, 1)[None, :, None].float().div(255)
        moments = video_vae._encode_clip((pixels - pixel_mean) / pixel_std)
        latents = DiagonalGaussianDistribution(moments).sample(generator=torch.Generator().manual_seed(42))
        latents = latents.to(torch.float16).float().cpu()
        if latents.shape[2] != 1:
            raise RuntimeError("reference image VAE must emit one latent frame")
        geometry = ImageReferenceGeometry(latent_height=latents.shape[3], latent_width=latents.shape[4])
        rows = patchify_video_latents((latents - latent_mean) / latent_std)
        return rows[None].to(self.device), geometry

    @torch.no_grad()
    def preprocess(self, batch: dict[str, Any]) -> PreparedInput:
        num_frames, height, width = batch["num_frames"], batch["height"], batch["width"]
        # The 66.7 GB BF16 text encoder and the FP32 VAEs do not coexist on one
        # A100-40G rank. Text encoding is the only phase that needs the encoder,
        # so it runs first with the VAE on host, then is offloaded before the
        # VAE comes back for the reference image and decode.
        self._move_codecs(torch.device("cpu"))
        self.text_encoder.load_to_device()
        try:
            global_block = self._encode_reference_prompt(batch["prompt"], batch["reference"])
            blocks = (global_block, *(self._encode_text(text) for text in batch["motion_prompts"]))
        finally:
            self.text_encoder.offload_to_cpu()
        self._move_codecs(self.device)
        clean_reference, geometry = self._encode_reference_image(batch["reference"])
        shape = torch.tensor(
            [
                video_latent_num_frames(num_frames),
                height // 16,
                width // 16,
                audio_latent_num_frames(num_frames),
            ],
            device=self.device,
            dtype=torch.long,
        )
        target_samples = int(shape[3]) * self.codecs.audio_vae.hop_length
        audio = batch["audio"][..., :target_samples].to(self.device, torch.float32)
        audio = torch.nn.functional.pad(audio, (0, target_samples - audio.shape[-1]))
        audio = audio.expand(2, -1) if audio.shape[0] == 1 else audio[:2]
        return PreparedInput(
            prompt_embeds=torch.cat([block[0] for block in blocks], dim=1),
            tag_blocks=tuple(block[1] for block in blocks),
            geometry=shape,
            references=[geometry],
            clean_reference_video=clean_reference,
            segment_starts=batch["segment_starts"],
            num_frames=num_frames,
            target_audio=audio.unsqueeze(1).contiguous(),
        )

    def _plan(self, prepared: PreparedInput) -> StreamingPlan:
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        return build_streaming_plan(
            text_token_tags=prepared.tag_blocks,
            references=prepared.references,
            num_reference_audio_latents=0,
            num_latent_frames=nlf,
            latent_height=height,
            latent_width=width,
            num_audio_latents=audio,
            segment_starts=prepared.segment_starts,
            policy=self.attention,
        )

    def _noise_state(self, prepared: PreparedInput, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        reference_noise = []
        for reference in prepared.references:
            noise = torch.randn(
                (
                    1,
                    VIDEO_LATENT_CHANNELS,
                    reference.num_latent_frames,
                    reference.latent_height,
                    reference.latent_width,
                ),
                generator=generator,
                device=self.device,
            )
            reference_noise.append(patchify_video_latents(noise))
        condition_noise = torch.cat(reference_noise)[None]
        condition = (
            REFERENCE_NOISE_AUGMENTATION * prepared.clean_reference_video
            + (1.0 - REFERENCE_NOISE_AUGMENTATION) * condition_noise
        )
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        video = torch.randn((1, VIDEO_LATENT_CHANNELS, nlf, height, width), generator=generator, device=self.device)
        # The audio noise is drawn only to keep the generator in step with the official runtime.
        torch.randn((1, 2 * audio, AUDIO_LATENT_CHANNELS), generator=generator, device=self.device)
        return patchify_video_latents(video)[None].cpu(), condition

    def _layout_to_device(self, layout: PackedSequence) -> PackedSequence:
        return PackedSequence(
            sequence_length=layout.sequence_length,
            position_ids=layout.position_ids.to(self.device),
            token_tags=layout.token_tags.to(self.device),
            video_indices=layout.video_indices.to(self.device),
            audio_indices=layout.audio_indices.to(self.device),
            text_indices=layout.text_indices.to(self.device),
            num_condition_video_rows=layout.num_condition_video_rows,
            num_condition_audio_rows=layout.num_condition_audio_rows,
        )

    def _run(
        self,
        cache: KVCache,
        layout_cpu: PackedSequence,
        timesteps: tuple[torch.Tensor, torch.Tensor],
        prefix_position_ids: torch.Tensor,
        *,
        text: torch.Tensor,
        video: torch.Tensor | None,
        audio: torch.Tensor | None,
        predict: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        layout = self._layout_to_device(layout_cpu)
        values, indices = timesteps
        return self.transformer(
            video=video,
            audio=audio,
            text=text,
            timestep=values.to(self.device),
            timestep_indices=indices.to(self.device),
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            prefix_position_ids=prefix_position_ids,
            kv_cache=cache,
            predict=predict,
        )

    def _prefill(
        self,
        cache: KVCache,
        layout: PackedSequence,
        *,
        entry_key: CacheKey,
        prefix_keys: tuple[CacheKey, ...],
        text: torch.Tensor,
        video: torch.Tensor | None = None,
    ) -> None:
        timesteps = build_row_timesteps(
            layout,
            video_timestep=1.0,
            audio_timestep=1.0,
            condition_video_timestep=REFERENCE_NOISE_AUGMENTATION,
            condition_audio_timestep=1.0,
        )
        cache.prepare(entry_key, prefix_keys, persist=True)
        prefix = cache.condition_prefix_position_ids()
        self._run(cache, layout, timesteps, prefix, text=text, video=video, audio=None, predict=False)

    def _forward_chunk(
        self,
        cache: KVCache,
        plan: StreamingPlan,
        state: H3State,
        sigma: H3Sigma,
        chunk_index: int,
        *,
        clean: bool,
        empty_prompt: torch.Tensor,
    ) -> H3State | None:
        layout = plan.chunk_layout(chunk_index)
        video_t = 1.0 if clean else 1.0 - float(sigma.video[0])
        audio_t = 1.0 if clean else 1.0 - float(sigma.audio[0])
        timesteps = build_row_timesteps(layout, video_timestep=video_t, audio_timestep=audio_t)
        entry_key = chunk_key(chunk_index) if clean else ("noisy", chunk_index)
        prefix_keys = plan.clean_prefix_keys(chunk_index) if clean else plan.noisy_prefix_keys(chunk_index)
        cache.prepare(entry_key, prefix_keys, persist=clean)
        prefix = cache.prefix_position_ids(chunk_index)
        output = self._run(
            cache, layout, timesteps, prefix, text=empty_prompt, video=state.video, audio=state.audio, predict=not clean
        )
        if output is None:
            return None
        video, audio = output
        return H3State(video=-video, audio=-audio)

    @torch.no_grad()
    def generate(
        self,
        prepared: PreparedInput,
        seed: int,
        num_steps: int,
        *,
        output_frames_file: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the video [1, 3, T, H, W] in [0, 1] and the decoded stereo audio [1, 2, S]."""
        t_generate_start = time.perf_counter()
        plan = self._plan(prepared)
        # A previous request may have parked the DiT / video VAE on host to keep
        # the peak under 40 GiB (see the deferred decode below).
        self._move_transformer(self.device)
        self.codecs.vae.to(torch.device("cpu"))
        torch.accelerator.empty_cache()
        lengths = tuple(tags.numel() for tags in prepared.tag_blocks)
        blocks = torch.split(prepared.prompt_embeds, lengths, dim=1)
        empty_prompt = blocks[0][:, :0]
        cache = KVCache(num_blocks=self.transformer.num_blocks, plan=plan)
        generator = torch.Generator(self.device).manual_seed(seed)
        noise_video, condition_video = self._noise_state(prepared, generator)
        scheduler = RenoiseScheduler(video_shift=VIDEO_FLOW_SHIFT, audio_shift=AUDIO_FLOW_SHIFT)
        scheduler.set_timesteps(num_steps, self.device)

        self._prefill(cache, plan.global_layout(), entry_key=GLOBAL_KEY, prefix_keys=(), text=blocks[0])
        self._prefill(
            cache,
            plan.reference_layout(),
            entry_key=REFERENCE_KEY,
            prefix_keys=(GLOBAL_KEY,),
            text=empty_prompt,
            video=condition_video,
        )
        cache.finalize_condition()
        t_prefill_done = time.perf_counter()

        audio_encoder = CausalAudioEncoder(self.codecs.audio_vae, prepared.target_audio)
        # Decode after the denoise loop: the FP32 video VAE is 10.4 GiB per rank
        # and leaving it resident with the DiT's 768p chunk activations exceeded a
        # 40 GB A100. Latent rows are ~0.25 GiB for the 3-segment sample.
        self.codecs.vae.to(torch.device("cpu"))
        torch.accelerator.empty_cache()
        video_chunks: list[torch.Tensor] = []
        audio_chunks: list[torch.Tensor] = []
        active_segment = None
        denoise_start = time.time()
        try:
            for chunk_index in range(plan.num_chunks):
                segment = plan.segment_index(chunk_index)
                if segment != active_segment:
                    self._prefill(
                        cache,
                        plan.prompt_layout(segment),
                        entry_key=prompt_key(segment),
                        prefix_keys=plan.fixed_keys(),
                        text=blocks[segment + 1],
                    )
                    active_segment = segment

                video_slice, audio_slice = plan.chunk_slices(chunk_index)
                audio_state = audio_encoder.encode_until(audio_slice.stop)
                state = H3State(noise_video[:, video_slice].to(self.device), audio_state)
                for step_index in range(num_steps):
                    sigma = scheduler.sigma_at(step_index, 1)
                    next_sigma = scheduler.sigma_at(step_index + 1, 1)
                    sigma = H3Sigma(sigma.video, torch.zeros_like(sigma.audio))
                    next_sigma = H3Sigma(next_sigma.video, torch.zeros_like(next_sigma.audio))
                    prediction = self._forward_chunk(
                        cache, plan, state, sigma, chunk_index, clean=False, empty_prompt=empty_prompt
                    )
                    step_noise = H3State(
                        torch.randn(state.video.shape, generator=generator, device=self.device),
                        torch.randn(state.audio.shape, generator=generator, device=self.device),
                    )
                    state = scheduler.step(state, prediction, sigma, next_sigma, step_noise)
                    state = H3State(state.video, audio_state)

                clean_sigma = H3Sigma(torch.zeros(1, device=self.device), torch.zeros(1, device=self.device))
                self._forward_chunk(cache, plan, state, clean_sigma, chunk_index, clean=True, empty_prompt=empty_prompt)
                cache.finish_chunk(chunk_index)
                video_chunks.append(state.video.detach().clone())
                audio_chunks.append(state.audio.detach().clone())
                if self._dit_rank == 0 and (chunk_index % 10 == 0 or chunk_index == plan.num_chunks - 1):
                    print(
                        f"[realita] chunk {chunk_index + 1}/{plan.num_chunks} "
                        f"elapsed {time.time() - denoise_start:.1f}s",
                        flush=True,
                    )
            t_loop_done = time.perf_counter()

            # The DiT is idle while the video VAE decodes; park it on host so the
            # decoder only competes with the remaining activations.
            t_decode_start = time.perf_counter()
            self._move_transformer(torch.device("cpu"))
            self.codecs.vae.to(self.device)
            torch.accelerator.empty_cache()
            video_decoder = self.codecs.create_video_decoder(prepared.geometry, prepared.num_frames)
            audio_decoder = self.codecs.create_audio_decoder(plan.num_audio_latents)
            t_decode_setup_done = time.perf_counter()
            video: torch.Tensor | None = None
            written = 0
            # The float32 [1,3,T,H,W] video is 26.6 GiB for the full 26-segment
            # sample, on every TP rank. Opt into a uint8 [T,H,W,3] buffer for long
            # runs (6.6 GiB) so four ranks stay inside the host's 251 GiB.
            uint8_output = os.environ.get("VLLM_OMNI_REALITA_UINT8_OUTPUT", "0") == "1"
            # Even the uint8 buffer is copied several times while the result travels
            # worker -> engine -> Omni (the 26-segment run OOM-killed the runner at
            # 251 GiB). When this file is set, rank 0 streams the decoded [T,H,W,3]
            # uint8 frames straight into an .npy memmap and the API result keeps
            # only a tiny placeholder.
            frames_file = output_frames_file or os.environ.get("VLLM_OMNI_REALITA_FRAMES_FILE") or None
            frames_mmap = None

            def store(frames: torch.Tensor) -> None:
                nonlocal video, written, frames_mmap
                if frames_file is not None:
                    if self._dit_rank != 0:
                        return
                    chunk = (frames.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 4, 1)[0].contiguous()
                    if frames_mmap is None:
                        frames_mmap = np.lib.format.open_memmap(
                            frames_file,
                            mode="w+",
                            dtype=np.uint8,
                            shape=(prepared.num_frames, chunk.shape[1], chunk.shape[2], 3),
                        )
                    frames_mmap[written : written + chunk.shape[0]] = chunk.cpu().numpy()
                    written += chunk.shape[0]
                    return
                if uint8_output:
                    chunk = (frames.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 4, 1)[0].contiguous()
                    if video is None:
                        video = torch.empty((prepared.num_frames, chunk.shape[1], chunk.shape[2], 3), dtype=torch.uint8)
                    video[written : written + chunk.shape[0]].copy_(chunk)
                    written += chunk.shape[0]
                    return
                if video is None:
                    video = torch.empty((*frames.shape[:2], prepared.num_frames, *frames.shape[3:]), dtype=frames.dtype)
                video[:, :, written : written + frames.shape[2]].copy_(frames)
                written += frames.shape[2]

            parallel_video_decode = frames_file is not None and self._dit_world > 1
            if parallel_video_decode:
                written = self._decode_video_parallel(video_chunks, prepared, video_decoder, frames_file)
            else:
                for rows in video_chunks:
                    for frames in video_decoder.push(rows):
                        store(frames)
                store(video_decoder.finish())
            t_video_done = time.perf_counter()
            audio_outputs: list[torch.Tensor] = []
            for rows in audio_chunks:
                audio_outputs.extend(audio.cpu() for _, audio in audio_decoder.push(rows))
            audio_outputs.append(audio_decoder.finish()[1].cpu())
            t_audio_done = time.perf_counter()
            if frames_file is not None:
                if written != prepared.num_frames:
                    raise RuntimeError(f"decoded {written} frames into {frames_file}, expected {prepared.num_frames}")
                if not parallel_video_decode:
                    if self._dit_rank == 0:
                        if frames_mmap is None:
                            raise RuntimeError(f"no frames were written into {frames_file}")
                        frames_mmap.flush()
                    del frames_mmap
                    frames_mmap = None
                video = torch.zeros((1, 8, 8, 3), dtype=torch.uint8)
            if self._dit_rank == 0:
                t_decode_done = time.perf_counter()
                print(
                    f"[realita-timing] prefill {t_prefill_done - t_generate_start:.1f}s "
                    f"loop {t_loop_done - t_prefill_done:.1f}s "
                    f"decode {t_decode_done - t_loop_done:.1f}s "
                    f"(setup {t_decode_setup_done - t_decode_start:.1f}s "
                    f"video {t_video_done - t_decode_setup_done:.1f}s "
                    f"audio {t_audio_done - t_video_done:.1f}s)",
                    flush=True,
                )
            return video, torch.cat(audio_outputs, dim=-1)
        finally:
            cache.clear()
            self.codecs.vae.to(torch.device("cpu"))
            torch.accelerator.empty_cache()

    @torch.no_grad()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        if req.is_dummy_run():
            return [DiffusionOutput(output=torch.zeros(1, 3, 1, 8, 8))]
        batch, seed, steps = self._request(req)
        extra_args = req.sampling_params.extra_args or {}
        preencode = bool(extra_args.get("preencode_mp4"))
        streaming_frames_file = _streaming_frames_path(req.request_id) if preencode else None
        t_forward_start = time.perf_counter()
        prepared = self.preprocess(batch)
        t_preprocess_done = time.perf_counter()
        try:
            video, audio = self.generate(prepared, seed, steps, output_frames_file=streaming_frames_file)
        except BaseException:
            if streaming_frames_file is not None and self._dit_rank == 0:
                _cleanup_streamed_frames(streaming_frames_file)
            raise
        t_generate_done = time.perf_counter()
        if self._dit_rank == 0:
            print(
                f"[realita-timing] preprocess {t_preprocess_done - t_forward_start:.1f}s "
                f"generate {t_generate_done - t_preprocess_done:.1f}s",
                flush=True,
            )
        if streaming_frames_file is not None or os.environ.get("VLLM_OMNI_REALITA_FRAMES_FILE"):
            num_frames = prepared.num_frames
        else:
            num_frames = video.shape[0] if video.dtype == torch.uint8 else video.shape[2]
        samples = round(num_frames * AUDIO_SAMPLE_RATE / FPS)
        waveform = audio[0, :, :samples].float()
        if waveform.shape[-1] < samples:
            waveform = torch.nn.functional.pad(waveform, (0, samples - waveform.shape[-1]))
        waveform_np = waveform.T.contiguous().numpy()

        if preencode and self._dit_rank == 0:
            assert streaming_frames_file is not None
            try:
                batch_frames = extra_args.get("preencode_batch_frames")
                if isinstance(batch_frames, bool) or not isinstance(batch_frames, int) or batch_frames <= 0:
                    batch_frames = 32
                mp4_bytes = _encode_streamed_frames(
                    streaming_frames_file,
                    waveform_np,
                    chunk_frames=batch_frames,
                    video_codec_options=normalize_video_codec_options(extra_args.get("video_codec_options")),
                )
            finally:
                _cleanup_streamed_frames(streaming_frames_file)
            return [
                DiffusionOutput(
                    output={
                        "video": mp4_bytes,
                        "audio": waveform_np,
                        "audio_sample_rate": AUDIO_SAMPLE_RATE,
                        "fps": FPS,
                    }
                )
            ]

        return [DiffusionOutput(output=(video, waveform_np, AUDIO_SAMPLE_RATE, FPS))]
