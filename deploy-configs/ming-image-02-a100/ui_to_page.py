#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""设计稿 → 可交互页面：用 Ming-Image-Layer 拆层 + 抠素材，供人和 agent 写 HTML。

这个脚本是「我自己当 PE」那条路的固化版本。它只做机械的活：

  1. 拿一张设计稿 + 一份**已经写细**的层规格提示词，调 Ming-Image-0.1-Design-Layer
     拆出「合成图 + N 层」（RGBA）；
  2. 校验自洽性：把 N 层按 alpha 叠回去，和合成图比误差（<3/255 算合格）；
  3. 从 image 层按 alpha 连通区域自动切出素材（图标等），落到 assets/。

**提示词不在这里生成** —— 那一环是 VLM 的活（看图写层规格），也是 skill 里
`use_pe` 本该做的事。实测：提示词只写「Layer 4: 页面背景」时背景层会全空、四层叠回
误差 142/255；把每层写到具体元素后降到 1.1/255。所以调这个脚本前先把 prompt 写细，
参照 layer_prompt_example.txt 的格式。

用法：
    python3 ui_to_page.py --image design.png --prompt layer_prompt.txt --outdir out/ \
        --endpoint http://127.0.0.1:8091 \
        --model /nfs-models/.../Ming-Image-0.1-Design-Layer --layers 4

产出：
    out/reference.png       输入设计稿副本
    out/layer_0_composite.png   合成图（模型自己的重构，用来校验）
    out/layer_1..N.png      各图层（RGBA，前景→背景）
    out/assets/icon_K.png   从 image 层切出的素材
    out/manifest.json       层信息 + 自洽误差 + 素材清单
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pybase64 as base64
import requests
from PIL import Image
from scipy import ndimage


def decompose(args, prompt: str, image_bytes: bytes) -> list[Image.Image]:
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(image_bytes).decode()},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "modalities": ["image"],
        "extra_body": {
            "num_layers": args.layers,
            "height": args.size,
            "width": args.size,
            "num_inference_steps": args.steps,
            "guidance_scale": args.cfg,
            "seed": args.seed,
        },
    }
    resp = requests.post(f"{args.endpoint}/v1/chat/completions", json=payload, timeout=3600)
    resp.raise_for_status()
    items = resp.json()["choices"][0]["message"]["content"]
    frames: list[Image.Image] = []
    for item in items:
        url = item.get("image_url", {}).get("url") if isinstance(item, dict) else None
        if not url:
            continue
        import io

        frames.append(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA"))
    if len(frames) != args.layers + 1:
        raise SystemExit(f"expected {args.layers + 1} frames (composite + layers), got {len(frames)}")
    return frames


def recompose_error(composite: Image.Image, layers: list[Image.Image]) -> tuple[float, float]:
    """把图层自底向上叠回去，和合成图比。误差大说明层序或层数写错了。"""
    page = np.asarray(composite, dtype=np.float32) / 255
    stack = [np.asarray(x, dtype=np.float32) / 255 for x in layers]
    out, alpha = stack[-1][:, :, :3].copy(), stack[-1][:, :, 3:4].copy()
    for layer in reversed(stack[:-1]):
        sa = layer[:, :, 3:4]
        out = layer[:, :, :3] * sa + out * (1 - sa)
        alpha = sa + alpha * (1 - sa)
    return (
        float(np.abs(out - page[:, :, :3]).mean() * 255),
        float(np.abs(alpha[:, :, 0] - page[:, :, 3]).mean() * 255),
    )


def extract_assets(image_layer: Image.Image, outdir: Path, min_px: int, pad: int, alpha_threshold: int) -> list[dict]:
    mask = np.asarray(image_layer)[:, :, 3] > alpha_threshold
    labels, count = ndimage.label(ndimage.binary_dilation(mask, iterations=6))
    outdir.mkdir(parents=True, exist_ok=True)
    found: list[dict] = []
    for index in range(1, count + 1):
        ys, xs = np.where(labels == index)
        if len(ys) < min_px:
            continue
        box = (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(image_layer.width, int(xs.max()) + pad),
            min(image_layer.height, int(ys.max()) + pad),
        )
        crop = image_layer.crop(box)
        name = f"icon_{len(found)}.png"
        crop.save(outdir / name)
        found.append({"file": name, "box": list(box), "size": list(crop.size), "px": int(len(ys))})
    return sorted(found, key=lambda x: x["box"][0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True, help="写细的层规格提示词文件")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8091")
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-asset-px", type=int, default=200)
    parser.add_argument("--asset-pad", type=int, default=8)
    parser.add_argument("--asset-layer", type=int, default=2, help="从第几层切素材（默认 2 = image 层）")
    parser.add_argument("--asset-alpha-threshold", type=int, default=40)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    image_bytes = Path(args.image).read_bytes()
    prompt = Path(args.prompt).read_text(encoding="utf-8").strip()

    frames = decompose(args, prompt, image_bytes)
    composite, layers = frames[0], frames[1:]

    Image.open(__import__("io").BytesIO(image_bytes)).save(outdir / "reference.png")
    composite.save(outdir / "layer_0_composite.png")
    for index, layer in enumerate(layers, start=1):
        layer.save(outdir / f"layer_{index}.png")

    err_rgb, err_alpha = recompose_error(composite, layers)
    assets = extract_assets(
        layers[min(args.asset_layer, len(layers)) - 1],
        outdir / "assets",
        args.min_asset_px,
        args.asset_pad,
        args.asset_alpha_threshold,
    )

    manifest = {
        "model": args.model,
        "layers": args.layers,
        "size": args.size,
        "steps": args.steps,
        "cfg": args.cfg,
        "recompose_error_rgb": round(err_rgb, 2),
        "recompose_error_alpha": round(err_alpha, 2),
        "recompose_ok": err_rgb < 3.0,
        "transparent_ratio": [round(float((np.asarray(layer)[:, :, 3] < 10).mean() * 100), 1) for layer in layers],
        "asset_layer": args.asset_layer,
        "assets": assets,
        "prompt": prompt,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"拆层完成：{len(frames)} 帧（1 合成 + {len(layers)} 层）")
    for index, layer in enumerate(layers, start=1):
        ratio = manifest["transparent_ratio"][index - 1]
        print(f"  layer_{index}: 透明 {ratio:5.1f}%")
    print(
        f"叠回自洽误差 rgb={err_rgb:.2f}/255 alpha={err_alpha:.2f}/255 "
        f"-> {'合格' if manifest['recompose_ok'] else '不合格，检查层序/层数/提示词'}"
    )
    print(f"切出素材 {len(assets)} 个 -> {outdir / 'assets'}")
    for asset in assets:
        print(f"  {asset['file']}  {asset['size'][0]}x{asset['size'][1]}  box={asset['box']}")


if __name__ == "__main__":
    main()
