#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-node (4x A100-40G) smoke runner for the ported SenseNova-Realita RefA2V pipeline.

Runs offline through ``Omni.generate`` on the overlaid worktree code. Mirrors the
official ``27_refa2v`` sample trimmed to its first three motion segments.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_MODEL = "/nfs-models/wuhanjisuan894/models/SenseNova-Realita-V1.0"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--text-encoder-tp", type=int, default=4)
    ap.add_argument("--ulysses-degree", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--segments-json", default="segments_3.json")
    ap.add_argument("--prompt-file", default="global_text.txt")
    ap.add_argument("--audio", default="audio_3seg.wav")
    ap.add_argument("--image", default="reference.jpg")
    ap.add_argument("--output-name", default="output.mp4")
    ap.add_argument("--distributed-executor-backend", default=None, choices=["ray", "mp", "uni"])
    ap.add_argument("--compile", action="store_true", help="let vLLM-Omni torch.compile the Realita transformer loop")
    ap.add_argument("--quantization-config", default=None, help='JSON, e.g. \'{"method":"fp8"}\'')
    return ap.parse_args()


def main() -> None:
    t_script = time.perf_counter()
    args = parse_args()
    inp = Path(args.input_dir)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    seg_doc = json.loads((inp / args.segments_json).read_text())
    segments = seg_doc["segments"] if isinstance(seg_doc, dict) else seg_doc
    source_fps = float(seg_doc.get("source_fps", 24)) if isinstance(seg_doc, dict) else 24.0
    prompt = (inp / args.prompt_file).read_text()
    image = Image.open(inp / args.image).convert("RGB")

    parallel = DiffusionParallelConfig(
        tensor_parallel_size=args.tp,
        text_encoder_tp_size=args.text_encoder_tp,
        ulysses_degree=args.ulysses_degree,
    )
    print(
        f"[realita-smoke] model={args.model} tp={args.tp} ulysses={args.ulysses_degree} "
        f"text_encoder_tp={args.text_encoder_tp} "
        f"size={args.width}x{args.height} segments={len(segments)} steps={args.steps}",
        flush=True,
    )

    t_construct = time.perf_counter()
    extra_omni_kwargs = {}
    if args.distributed_executor_backend:
        extra_omni_kwargs["distributed_executor_backend"] = args.distributed_executor_backend
        if args.distributed_executor_backend == "ray":
            extra_omni_kwargs["num_gpus"] = args.tp
            # Ray's executor calls ray.init() from the orchestrator thread; with
            # Ray 2.61 that block hangs in CoreWorker construction. Initialize
            # the driver connection up front on the main thread instead.
            import ray

            if not ray.is_initialized():
                ray.init(address=os.environ.get("RAY_ADDRESS"), ignore_reinit_error=True)
    if args.quantization_config:
        extra_omni_kwargs["quantization_config"] = json.loads(args.quantization_config)
    omni = Omni(
        model=args.model,
        model_class_name="SenseNovaRealitaPipeline",
        parallel_config=parallel,
        enforce_eager=not args.compile,
        max_num_seqs=1,
        enable_diffusion_pipeline_profiler=True,
        stage_init_timeout=1800,
        init_timeout=1800,
        **extra_omni_kwargs,
    )
    print(f"[realita-smoke] Omni init {time.perf_counter() - t_construct:.1f}s", flush=True)

    try:
        t0 = time.perf_counter()
        result = omni.generate(
            {
                "prompt": prompt,
                "multi_modal_data": {"image": image, "audio": str(inp / args.audio)},
            },
            OmniDiffusionSamplingParams(
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                seed=args.seed,
                extra_args={"segments": segments, "source_fps": source_fps},
            ),
        )
        dt = time.perf_counter() - t0
        output = result[0] if isinstance(result, list) else result

        frames_file = os.environ.get("VLLM_OMNI_REALITA_FRAMES_FILE")
        if frames_file:
            # The worker streamed the frames to a memmap; the API result only
            # carries a tiny placeholder.
            frames = np.load(frames_file, mmap_mode="r")
        else:
            frames = np.asarray(output.images[0] if isinstance(output.images, list) else output.images)
            while frames.ndim > 4:
                frames = frames[0]
        mm = output.multimodal_output or {}
        scale = 255.0 if frames.dtype == np.uint8 else 1.0
        # Full-array std on the 6.6 GB 26-segment video made numpy materialize a
        # float64 copy (~5 min of the post run). Sample up to 64 frames instead.
        stats_stride = max(1, int(frames.shape[0]) // 64)
        stats_frames = frames[::stats_stride]
        frames_std = float(stats_frames.std()) / scale
        print(
            f"[realita-smoke] generate {dt:.1f}s frames={frames.shape} dtype={frames.dtype} "
            f"std={frames_std:.4f} min={float(stats_frames.min()):.3f} max={float(stats_frames.max()):.3f}",
            flush=True,
        )

        if frames.dtype != np.uint8:
            np.clip(frames, 0.0, 1.0, out=frames)
            frames_u8 = (frames * 255.0).astype(np.uint8)
        else:
            frames_u8 = frames

        audio = mm.get("audio")
        fps = float(mm.get("fps", 24.0))
        sample_rate = int(mm.get("audio_sample_rate", 32000))
        mp4 = mux_video_audio_bytes(
            frames_u8,
            np.asarray(audio) if audio is not None else None,
            fps=fps,
            audio_sample_rate=sample_rate,
        )
        (out / args.output_name).write_bytes(mp4)
        post_generate_seconds = time.perf_counter() - t0 - dt

        summary = {
            "model": args.model,
            "tp": args.tp,
            "text_encoder_tp": args.text_encoder_tp,
            "width": args.width,
            "height": args.height,
            "num_frames": int(frames.shape[0]),
            "frames_dtype": str(frames.dtype),
            "frames_std": frames_std,
            "frames_std_sampled": stats_stride > 1,
            "pixel_dtype": str(frames.dtype),
            "fps": fps,
            "audio_sample_rate": sample_rate,
            "audio_shape": list(np.asarray(audio).shape) if audio is not None else None,
            "generate_seconds": dt,
            "post_generate_seconds": post_generate_seconds,
            "total_seconds": time.perf_counter() - t_script,
            "segments": len(segments),
            "steps": args.steps,
            "mp4_bytes": len(mp4),
            "frames_file": frames_file,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        try:
            omni.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
