#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Assemble a vLLM MiniMax-H3 Turbo partition without copying model weights.

The fused transformer, base components, and output must already live on the
same filesystem.  The output contains relative symlinks plus a real
``model_index.json`` whose recommended ``base_schedule`` has N+1 sigma
boundaries for N transformer evaluations. Requests may still select another
step count; the runtime then builds the corresponding uniform N+1 grid.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from .lora_provenance import fusion_provenance, read_lora_checkpoint_metadata
except ImportError:  # direct `python tools/.../assemble_distilled_partition.py`
    from lora_provenance import fusion_provenance, read_lora_checkpoint_metadata

COMPONENTS = ("audio_vae", "processor", "text_encoder", "tokenizer", "video_vae")


def uniform_base_schedule(num_inference_steps: int) -> list[float]:
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be at least 1")
    return [float(num_inference_steps - index) / num_inference_steps for index in range(num_inference_steps + 1)]


def lora_merge_scale(path: Path) -> dict[str, float | int]:
    """Compatibility helper for callers that only need declared scale metadata."""
    metadata = read_lora_checkpoint_metadata(path, with_sha256=False)
    alpha: int | float = int(metadata.lora_alpha) if metadata.lora_alpha.is_integer() else metadata.lora_alpha
    return {
        "lora_alpha": alpha,
        "lora_rank": metadata.lora_rank,
        "effective_lora_scale": metadata.effective_lora_scale,
    }


def _relative_symlink(target: Path, link: Path) -> None:
    if link.exists() or link.is_symlink():
        raise FileExistsError(f"refusing to replace existing path: {link}")
    link.symlink_to(os.path.relpath(target.resolve(), start=link.parent.resolve()))


def assemble(
    *,
    base_partition: Path,
    fused_transformer: Path,
    output: Path,
    num_inference_steps: int,
    video_shift: float,
    audio_shift: float,
    source_lora: str | None,
    lora_checkpoint: Path,
    base_schedule: list[float] | None = None,
    two_time_gate: float | None = None,
    external_fusion_audit: str | None = None,
) -> None:
    index_path = base_partition / "model_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"base model index is missing: {index_path}")
    if not fused_transformer.is_dir():
        raise FileNotFoundError(f"fused transformer directory is missing: {fused_transformer}")
    if output.exists():
        raise FileExistsError(f"refusing to modify existing output: {output}")

    if external_fusion_audit is None:
        provenance = fusion_provenance(
            base_transformer=base_partition / "transformer",
            fused_transformer=fused_transformer,
            lora_checkpoint=lora_checkpoint,
        )
    else:
        # `verify_lora_fusion` understands the LightX2V Turbo layout only. HyperFlow has a
        # different target set (it adds endpoint_time_embedder), so its fusion is audited by
        # `tools/minimax_h3/bake_hyperflow_lora.py` instead. Record that explicitly rather
        # than emitting a verification block that never ran.
        metadata = read_lora_checkpoint_metadata(lora_checkpoint)
        alpha: int | float = int(metadata.lora_alpha) if metadata.lora_alpha.is_integer() else metadata.lora_alpha
        provenance = {
            "source_lora": metadata.source_lora,
            "source_lora_sha256": metadata.source_lora_sha256,
            "lora_rank": metadata.lora_rank,
            "lora_alpha": alpha,
            "effective_lora_scale": metadata.effective_lora_scale,
            "fusion_verification": {"method": "external", "verified_by": external_fusion_audit},
        }
    if source_lora is not None and Path(source_lora).name != provenance["source_lora"]:
        raise ValueError(f"--source-lora names {source_lora!r}, but --lora-checkpoint is {provenance['source_lora']!r}")

    model_index = json.loads(index_path.read_text(encoding="utf-8"))
    release = model_index.get("_minimax_h3")
    if not isinstance(release, dict) or release.get("partition") not in {"fl2va", "ref2va"}:
        raise ValueError(f"invalid MiniMax-H3 partition metadata in {index_path}")

    if base_schedule is None:
        schedule = uniform_base_schedule(num_inference_steps)
    else:
        schedule = [float(value) for value in base_schedule]
        # A distilled release ships the exact positions it was trained on; a grid of the
        # wrong length would silently describe a different number of evaluations.
        if len(schedule) != num_inference_steps + 1:
            raise ValueError(
                f"--base-schedule has {len(schedule)} boundaries, but "
                f"--num-inference-steps {num_inference_steps} needs {num_inference_steps + 1}"
            )
    release["base_schedule"] = schedule
    release["sigma_shift_scales"] = {"video": float(video_shift), "audio": float(audio_shift)}
    release["distilled"] = {
        "num_inference_steps": num_inference_steps,
        "recommended_num_inference_steps": num_inference_steps,
        # Two-time (HyperFlow) releases condition on the interval, so the grid is not
        # interchangeable with a uniform one of another step count.
        "supports_num_inference_steps_override": two_time_gate is None,
        "source_lora": provenance["source_lora"],
        "schedule_semantics": "recommended N+1 sigma boundaries for N transformer evaluations",
    }
    release["distilled"].update({key: value for key, value in provenance.items() if key != "source_lora"})

    if two_time_gate is not None:
        # Consumed by `_read_two_time_gate`: the pipeline installs the two-time embedder
        # before the weight stream and validates that the endpoint branch was loaded.
        release["two_time"] = {"gate": float(two_time_gate)}

    output.mkdir(parents=True)
    for component in COMPONENTS:
        source = base_partition / component
        if not source.exists():
            raise FileNotFoundError(f"base component is missing: {source}")
        _relative_symlink(source, output / component)
    _relative_symlink(fused_transformer, output / "transformer")
    (output / "model_index.json").write_text(
        json.dumps(model_index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-partition", type=Path, required=True)
    parser.add_argument("--fused-transformer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-inference-steps", type=int, required=True)
    parser.add_argument("--video-shift", type=float, required=True)
    parser.add_argument("--audio-shift", type=float, default=3.0)
    parser.add_argument("--source-lora")
    parser.add_argument(
        "--base-schedule",
        help="Comma-separated sigma boundaries (N+1 for N steps). Defaults to a uniform grid; "
        "a distilled release must pass its own grid.",
    )
    parser.add_argument(
        "--external-fusion-audit",
        default=None,
        metavar="TOOL",
        help="Name the tool that audited the fusion when this assembler cannot (e.g. "
        "`tools/minimax_h3/bake_hyperflow_lora.py`). Recorded verbatim in provenance; "
        "omit to run the built-in Turbo audit.",
    )
    parser.add_argument(
        "--two-time-gate",
        type=float,
        default=None,
        help="Declare `_minimax_h3.two_time.gate` for a HyperFlow-style interval adapter.",
    )
    parser.add_argument(
        "--lora-checkpoint",
        type=Path,
        required=True,
        help="The exact LoRA fused into the transformer; its SHA, scale and sampled tensor math are verified.",
    )
    args = parser.parse_args()
    if args.base_schedule is not None:
        args.base_schedule = [float(part) for part in args.base_schedule.split(",") if part.strip()]
    assemble(**vars(args))


if __name__ == "__main__":
    main()
