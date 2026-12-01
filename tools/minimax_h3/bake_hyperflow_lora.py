#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bake the HyperFlow 8-step LoRA (``VideoRebirthAI/hyperflow``) into a H3 partition.

HyperFlow is not a plain adapter: 4 of its 316 modules target ``endpoint_time_embedder``,
a module that does not exist in the base checkpoint. The second time branch is the
released embedder plus the adapter's endpoint delta, so this tool writes **new** tensors
(``time_embedder.endpoint.*``) next to the patched ones.

The one thing to get right
--------------------------
The released embedder gets *two different* deltas:

    time_embedder.proj_in.weight           <- released + delta(time_embedder)
    time_embedder.endpoint.proj_in.weight  <- released + delta(endpoint_time_embedder)

Both start from the **released** tensor. Patching ``time_embedder.proj_in`` in place and
then deriving the endpoint from it would fold the first delta into the second branch --
the model would still run, both branches would just be wrong in the same direction. This
tool snapshots the released tensors before patching for exactly that reason.

Usage (from the repository root -- the shared helpers are imported by absolute package
path, same convention as ``tools/minimax_h3_turbo/``):

    # 0) validate the LoRA against the base without reading 62 GB
    python tools/minimax_h3/bake_hyperflow_lora.py \
        --base /nfs-models/wuhanjisuan894/models/MiniMax-H3/FL2VA/transformer \
        --lora /nfs-models/wuhanjisuan894/models/MiniMax-H3-HyperFlow-LoRA/minimax_h3_hyperflow_8step_v1.0.safetensors \
        --dry-run

    # 1) bake a real partition (reads 62 GB, writes 62 GB; pure CPU)
    python tools/minimax_h3/bake_hyperflow_lora.py \
        --base /nfs-models/wuhanjisuan894/models/MiniMax-H3/FL2VA/transformer \
        --lora <...>/minimax_h3_hyperflow_8step_v1.0.safetensors \
        --output /nfs-models/wuhanjisuan894/models/MiniMax-H3-FL2VA-HyperFlow8-BF16/transformer

    # 2) self-check the tensor transforms only (no weights touched)
    python tools/minimax_h3/bake_hyperflow_lora.py --self-test

Do not use ``diffusers.load_lora_weights``: the adapter's second time branch only exists
once the two-time embedder is installed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tools.minimax_h3.bake_turbo_lora import (
    read_safetensors_header,
    reorder_qkv_to_interleaved,
    swap_swiglu_halves,
)

# PEFT "default" adapter naming, and HyperFlow's shorter form.
_LORA_A_SUFFIXES = (".lora_A.default.weight", ".lora_A.weight")
_LORA_B_SUFFIXES = (".lora_B.default.weight", ".lora_B.weight")

# HyperFlow ships rank 256 / alpha 256 -> fusion scale 1.0. Still read per file: the
# Turbo family has a documented case of two neighbouring releases differing 16x.
_EXPECTED_RANK = 256
_EXPECTED_MODULES = 316
_EXPECTED_BLOCKS = 50
_EXPECTED_REFINER_BLOCKS = 2
_EXPECTED_SIGMA_POINTS = 9

# Every HyperFlow key is rooted at `transformer.` (the subfolder it was trained on).
_ROOT = "transformer."

# Diffusers module suffix -> (native suffix, slot). Mirrors bake_turbo_lora's table.
_MODULE_MAP: dict[str, tuple[str, str]] = {
    ".attn.to_q": (".attn.qkv_proj.weight", "q"),
    ".attn.to_k": (".attn.qkv_proj.weight", "k"),
    ".attn.to_v": (".attn.qkv_proj.weight", "v"),
    ".attn.to_out.0": (".attn.out_proj.weight", "plain"),
    ".ff.net.0.proj": (".mlp.fc1.weight", "swiglu"),
    ".ff.net.2": (".mlp.fc2.weight", "plain"),
}

_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    # Longest first: token_refiner also starts with a block-like path.
    ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
    ("transformer_blocks.", "blocks."),
)

# The embedders are not blocks: each entry is (written key, released key it starts from).
# For the base embedder both are the same tensor (patched in place); for the endpoint
# branch the written key is new and the released key is the base embedder's tensor.
_EMBEDDER_MAP: dict[str, tuple[str, str]] = {
    "time_embedder.linear_1": ("time_embedder.proj_in.weight", "time_embedder.proj_in.weight"),
    "time_embedder.linear_2": ("time_embedder.proj_out.weight", "time_embedder.proj_out.weight"),
    "endpoint_time_embedder.linear_1": (
        "time_embedder.endpoint.proj_in.weight",
        "time_embedder.proj_in.weight",
    ),
    "endpoint_time_embedder.linear_2": (
        "time_embedder.endpoint.proj_out.weight",
        "time_embedder.proj_out.weight",
    ),
}

# These must be written in float32; the engine keeps both embedders fp32.
_FP32_TARGETS = frozenset(
    {
        "time_embedder.proj_in.weight",
        "time_embedder.proj_out.weight",
        "time_embedder.endpoint.proj_in.weight",
        "time_embedder.endpoint.proj_out.weight",
    }
)


@dataclass
class Target:
    """One written tensor and the factor pairs that feed it."""

    out_key: str
    released_key: str
    # One entry per contributing module: q/k/v share a fused target, so a single slot
    # cannot describe it.
    slots: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    a_keys: list[str] = field(default_factory=list)
    b_keys: list[str] = field(default_factory=list)

    @property
    def is_new(self) -> bool:
        return self.out_key != self.released_key


@dataclass
class Plan:
    targets: dict[str, Target] = field(default_factory=dict)
    rank: int = 0
    alpha: float | None = None
    gate: float | None = None
    sigmas: list[float] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def num_modules(self) -> int:
        return sum(len(t.a_keys) for t in self.targets.values())


def _strip_root(module: str) -> str:
    return module[len(_ROOT) :] if module.startswith(_ROOT) else module


def _split_pair(key: str) -> tuple[str, str, str]:
    """``...module.lora_A[.default].weight`` -> (module, side, suffix)."""
    for suffix in _LORA_A_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], "a", suffix
    for suffix in _LORA_B_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], "b", suffix
    raise ValueError(f"unrecognised HyperFlow tensor (not a PEFT lora_A/lora_B pair): {key}")


def resolve_target(module: str) -> tuple[str, str, str]:
    """Diffusers module path -> (written key, released key, slot)."""
    module = _strip_root(module)
    if module in _EMBEDDER_MAP:
        out_key, released_key = _EMBEDDER_MAP[module]
        return out_key, released_key, "plain"

    for suffix, (native_suffix, slot) in _MODULE_MAP.items():
        if module.endswith(suffix):
            prefix = module[: -len(suffix)]
            for src, dst in _PREFIX_MAP:
                if prefix.startswith(src):
                    base_key = dst + prefix[len(src) :] + native_suffix
                    return base_key, base_key, slot
            raise ValueError(f"HyperFlow module has an unmapped block prefix: {module}")
    raise ValueError(f"HyperFlow module has an unmapped suffix: {module}")


def build_plan(lora_path: Path, *, strict: bool = True) -> Plan:
    """Validate the adapter's structure and lay out every written tensor.

    ``strict=False`` keeps the per-module layout checks but drops the published-artifact
    size assertions (316 modules / rank 256 / 50 blocks). Tests use it to drive a tiny
    adapter through the real code path; the CLI always runs strict.
    """
    header = read_safetensors_header(lora_path)
    metadata = header.get("__metadata__") or {}
    keys = [k for k in header if k != "__metadata__"]

    factors: dict[str, dict[str, str]] = {}
    ranks: set[int] = set()
    blocks: set[int] = set()
    refiner: set[int] = set()
    for key in keys:
        module, side, _ = _split_pair(key)
        factors.setdefault(module, {})[side] = key
        if side == "a":
            ranks.add(header[key]["shape"][0])

    plan = Plan(metadata=metadata)
    for module, halves in sorted(factors.items()):
        if "a" not in halves or "b" not in halves:
            raise ValueError(f"HyperFlow module {module} is missing its lora_A or lora_B half")
        out_key, released_key, slot = resolve_target(module)
        target = plan.targets.setdefault(out_key, Target(out_key=out_key, released_key=released_key))
        target.slots.append(slot)
        target.modules.append(module)
        target.a_keys.append(halves["a"])
        target.b_keys.append(halves["b"])

        if match := re.search(r"transformer_blocks\.(\d+)\.", module):
            blocks.add(int(match.group(1)))
        if match := re.search(r"refiner_blocks\.(\d+)\.", module):
            refiner.add(int(match.group(1)))

    if len(ranks) != 1:
        raise ValueError(f"mixed LoRA ranks are not supported: {sorted(ranks)}")
    plan.rank = ranks.pop()
    if strict and plan.rank != _EXPECTED_RANK:
        raise ValueError(f"expected rank {_EXPECTED_RANK}, got {plan.rank}")

    alpha = metadata.get("lora_alpha", metadata.get("alpha"))
    if alpha is None:
        raise SystemExit("the adapter declares no lora_alpha/alpha; fusion scale is underivable")
    plan.alpha = float(alpha)

    gate = metadata.get("hyperflow_gate")
    if gate is None:
        raise SystemExit("the adapter declares no hyperflow_gate; two-time conditioning is underivable")
    plan.gate = float(gate)

    raw_sigmas = metadata.get("hyperflow_sigmas")
    if raw_sigmas is None:
        raise SystemExit("the adapter declares no hyperflow_sigmas grid")
    # safetensors metadata is string-only, so the grid arrives as JSON text.
    try:
        plan.sigmas = [float(v) for v in json.loads(raw_sigmas)]
    except (TypeError, ValueError):
        plan.sigmas = [float(v) for v in str(raw_sigmas).strip("[]").split(",") if v.strip()]

    if strict and len(blocks) != _EXPECTED_BLOCKS:
        raise ValueError(f"transformer_blocks cover {len(blocks)}/{_EXPECTED_BLOCKS}; the adapter is incomplete")
    if strict and len(refiner) != _EXPECTED_REFINER_BLOCKS:
        raise ValueError(f"refiner_blocks cover {len(refiner)}/{_EXPECTED_REFINER_BLOCKS}")
    if strict and plan.num_modules != _EXPECTED_MODULES:
        raise ValueError(f"expected {_EXPECTED_MODULES} modules, got {plan.num_modules}")
    for required in ("time_embedder.proj_in.weight", "time_embedder.endpoint.proj_in.weight"):
        if required not in plan.targets:
            raise ValueError(f"the adapter does not carry {required}; it is not HyperFlow")
    if strict and len(plan.sigmas) != _EXPECTED_SIGMA_POINTS:
        raise ValueError(f"expected {_EXPECTED_SIGMA_POINTS} sigma points, got {len(plan.sigmas)}")

    for out_key, target in plan.targets.items():
        if any(slot in ("q", "k", "v") for slot in target.slots):
            if sorted(target.slots) != ["k", "q", "v"]:
                raise ValueError(f"{out_key} expects q/k/v deltas, got {sorted(target.slots)}")
        elif len(target.slots) != 1:
            raise ValueError(f"{out_key} received {len(target.slots)} deltas, expected 1")
    return plan


def fusion_scale(plan: Plan, override: float | None) -> float:
    if override is not None:
        return override
    assert plan.alpha is not None
    return plan.alpha / plan.rank


def compute_delta(
    release,
    target: Target,
    *,
    scale: float,
    num_heads: int,
    head_dim: int,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Assemble one written tensor's delta in native layout."""
    slots: dict[str, torch.Tensor] = {}
    for module, a_key, b_key in zip(target.modules, target.a_keys, target.b_keys):
        a = release.get_tensor(a_key).to(compute_dtype)
        b = release.get_tensor(b_key).to(compute_dtype)
        slots[resolve_target(module)[2]] = torch.mm(b, a)

    if "plain" in slots:
        return slots["plain"] * scale
    if "swiglu" in slots:
        return swap_swiglu_halves(slots["swiglu"]) * scale
    fused = reorder_qkv_to_interleaved(slots["q"], slots["k"], slots["v"], num_heads=num_heads, head_dim=head_dim)
    return fused * scale


def bake(
    *,
    base_dir: Path,
    lora_path: Path,
    out_dir: Path,
    plan: Plan,
    scale: float,
    compute_dtype: torch.dtype,
) -> list[tuple[str, float]]:
    config = json.loads((base_dir / "config.json").read_text())
    num_heads = config["num_attention_heads"]
    head_dim = config["attention_head_dim"]

    index_path = base_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]

    missing = sorted(t.released_key for t in plan.targets.values() if t.released_key not in weight_map)
    if missing:
        raise SystemExit(
            f"{len(missing)} targets do not exist in the base checkpoint:\n  "
            + "\n  ".join(missing[:6])
            + "\nThe adapter and the base partition do not match (wrong partition?)."
        )

    by_shard: dict[str, list[Target]] = {}
    for target in plan.targets.values():
        by_shard.setdefault(weight_map[target.released_key], []).append(target)

    out_dir.mkdir(parents=True, exist_ok=True)
    ratios: list[tuple[str, float]] = []
    shards = sorted(set(weight_map.values()))
    # (key, shard) pairs: the shard must be recorded while writing. Deriving it later from
    # the key is wrong -- a new key has no entry in the base weight_map to inherit from.
    new_keys: list[tuple[str, str]] = []

    with safe_open(str(lora_path), framework="pt", device="cpu") as release:
        for position, shard in enumerate(shards, start=1):
            targets = by_shard.get(shard, [])
            print(f"[{position}/{len(shards)}] {shard}  ({len(targets)} tensors)", flush=True)

            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(base_dir / shard), framework="pt", device="cpu") as src:
                for key in src.keys():
                    tensors[key] = src.get_tensor(key)

            # Snapshot every released tensor an endpoint branch starts from BEFORE any
            # in-place patch, so the base embedder's delta cannot leak into it.
            released: dict[str, torch.Tensor] = {}
            for target in targets:
                if target.is_new and target.released_key not in released:
                    released[target.released_key] = tensors[target.released_key].to(compute_dtype).clone()

            for target in targets:
                delta = compute_delta(
                    release,
                    target,
                    scale=scale,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    compute_dtype=compute_dtype,
                )
                origin = released.get(target.released_key)
                if origin is None:
                    origin = tensors[target.released_key].to(compute_dtype)
                if delta.shape != origin.shape:
                    raise SystemExit(
                        f"delta shape mismatch for {target.out_key}: "
                        f"delta={tuple(delta.shape)} base={tuple(origin.shape)}"
                    )
                ratios.append((target.out_key, (delta.norm() / origin.norm().clamp_min(1e-12)).item()))
                out_dtype = torch.float32 if target.out_key in _FP32_TARGETS else tensors[target.out_key].dtype
                tensors[target.out_key] = (origin + delta).to(out_dtype)
                del delta

            for target in targets:
                # A new branch needs its *non-LoRA* parameters too. The adapter only carries
                # weight deltas, but the endpoint module also owns biases -- leaving them out
                # leaves the parameter uninitialised and vLLM refuses the checkpoint with
                # "these weights were not initialized". They come from the released branch
                # unchanged, exactly like the endpoint's weight baseline.
                if not target.is_new or not target.out_key.endswith(".weight"):
                    continue
                stem = target.out_key[: -len(".weight")]
                released_stem = target.released_key[: -len(".weight")]
                for suffix in (".bias",):
                    source = released_stem + suffix
                    destination = stem + suffix
                    if source in tensors and destination not in tensors:
                        tensors[destination] = tensors[source].clone()
                        new_keys.append((destination, shard))
            released.clear()

            save_file(tensors, str(out_dir / shard), metadata={"format": "pt"})
            del tensors

    for entry in sorted(base_dir.iterdir()):
        if entry.name in shards or entry.is_dir():
            continue
        shutil.copy2(entry, out_dir / entry.name)

    # New keys change the index: weight_map entries plus total_size.
    moved = [t for t in plan.targets.values() if t.is_new]
    if moved or new_keys:
        document = json.loads(index_path.read_text())
        for target in moved:
            document["weight_map"][target.out_key] = weight_map[target.released_key]
        for key, shard in new_keys:
            document["weight_map"][key] = shard
        total = 0
        for shard in shards:
            with safe_open(str(out_dir / shard), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    tensor = handle.get_slice(key)
                    numel = 1
                    for dim in tensor.get_shape():
                        numel *= int(dim)
                    total += numel * _dtype_size(tensor.get_dtype())
        document.setdefault("metadata", {})["total_size"] = total
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(document, indent=2) + "\n")

    return ratios


_DTYPE_BYTES = {
    "F32": 4, "F16": 2, "BF16": 2, "F64": 8,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}  # fmt: skip


def _dtype_size(name: str) -> int:
    return _DTYPE_BYTES[name]


def _write_two_time_metadata(plan: Plan, out_dir: Path) -> None:
    """Record the contract the engine needs to enable two-time conditioning."""
    assert plan.gate is not None
    (out_dir / "hyperflow_two_time.json").write_text(
        json.dumps({"gate": plan.gate, "sigmas": plan.sigmas, "rank": plan.rank, "alpha": plan.alpha}, indent=2) + "\n"
    )


def self_test() -> int:
    """Round-trip the tensor transforms; touches no weights."""
    q = torch.randn(4 * 2, 3)
    k = torch.randn(4 * 2, 3)
    v = torch.randn(4 * 2, 3)
    fused = reorder_qkv_to_interleaved(q, k, v, num_heads=4, head_dim=2)
    from tools.minimax_h3.bake_turbo_lora import reorder_interleaved_to_qkv

    back = reorder_interleaved_to_qkv(fused, num_heads=4, head_dim=2)
    assert all(torch.equal(a, b) for a, b in zip((q, k, v), back)), "qkv interleave is not invertible"

    value, gate = torch.randn(6, 2), torch.randn(6, 2)
    assert torch.equal(swap_swiglu_halves(torch.cat([gate, value])), torch.cat([value, gate]))

    assert resolve_target("transformer.time_embedder.linear_1") == (
        "time_embedder.proj_in.weight",
        "time_embedder.proj_in.weight",
        "plain",
    )
    out_key, released_key, _ = resolve_target("transformer.endpoint_time_embedder.linear_1")
    assert (out_key, released_key) == ("time_embedder.endpoint.proj_in.weight", "time_embedder.proj_in.weight")
    print("self-test OK")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, help="base transformer dir (partition layout)")
    parser.add_argument("--lora", type=Path, help="hyperflow .safetensors")
    parser.add_argument("--output", type=Path, help="output transformer dir")
    parser.add_argument("--scale", type=float, default=None, help="override alpha/rank")
    parser.add_argument("--dry-run", action="store_true", help="validate the plan, write nothing")
    parser.add_argument("--self-test", action="store_true", help="check tensor transforms only")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    if args.lora is None:
        raise SystemExit("--lora is required")
    if args.base is None:
        raise SystemExit("--base is required")

    plan = build_plan(args.lora)
    scale = fusion_scale(plan, args.scale)
    new_targets = sorted(k for k, t in plan.targets.items() if t.is_new)
    print(f"modules={plan.num_modules}  written tensors={len(plan.targets)}")
    print(f"rank={plan.rank} alpha={plan.alpha} scale={scale:g} gate={plan.gate} sigmas={len(plan.sigmas)}")
    print(f"new tensors ({len(new_targets)}): {new_targets}")

    if args.dry_run:
        config = json.loads((args.base / "config.json").read_text())
        weight_map = json.loads((args.base / "model.safetensors.index.json").read_text())["weight_map"]
        missing = sorted(t.released_key for t in plan.targets.values() if t.released_key not in weight_map)
        if missing:
            print(f"!! {len(missing)} targets missing from the base, e.g. {missing[:4]}")
            return 1
        print(f"dry-run OK against base ({len(weight_map)} base tensors, {config['num_layers']} layers)")
        return 0

    if args.output is None:
        raise SystemExit("--output is required unless --dry-run")
    ratios = bake(
        base_dir=args.base,
        lora_path=args.lora,
        out_dir=args.output,
        plan=plan,
        scale=scale,
        compute_dtype=torch.float32,
    )
    _write_two_time_metadata(plan, args.output)

    ordered = sorted(r for _, r in ratios)
    median = ordered[len(ordered) // 2]
    print(f"patched {len(ratios)} tensors")
    print(f"||delta|| / ||W|| : min={ordered[0]:.4f} median={median:.4f} max={ordered[-1]:.4f}")
    print("A median far above ~1.0 usually means the fusion scale is wrong.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
