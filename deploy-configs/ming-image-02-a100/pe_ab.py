#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""PE（提示词改写）A/B + 锐度量化。

回答两个问题：
  1. 官方要求的「提示词增强」到底改变多少？
  2. 出图「虚化」是模型特性，还是步数/TeaCache 造成的？

做法：同一批 prompt，跑三种配置，每个产物算高频能量（Laplacian 绝对值均值）：
  A 原始 prompt + 官方配置（12 步、无缓存）
  B PE 后的 prompt + 官方配置
  C 原始 prompt + 加速档（8 步 + TeaCache 0.4）   ← 用来判断虚化是否由加速档造成

用法（在能访问服务与 NFS 的节点上）：
  python3 pe_ab.py --endpoint http://127.0.0.1:8091 \
      --model /nfs-models/wuhanjisuan894/models/Ming-Image-0.2-Design \
      --cases /nfs-models/wuhanjisuan894/ming02/h3i_prompts.json \
      --pe /nfs-models/wuhanjisuan894/ming02/pe_prompts.json \
      --outdir /nfs-models/wuhanjisuan894/ming02/peab --size 2048

注意：B 模式要求服务端是官方配置（12 步、无缓存）的实例；C 模式要求加速档实例。
两种实例需分别启动，两次调用本脚本并指定 --mode。
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pybase64 as base64
from PIL import Image


def sharpness(img: Image.Image) -> float:
    """高频能量：4 邻域 Laplacian 绝对值均值（×1e-3）。越大越锐。

    纯 numpy 实现，避免依赖 scipy（节点上不一定有）。与 scipy.ndimage.laplace
    用的是同一个卷积核，绝对数值略有差别，但同管线下的相对比较一致。
    """
    g = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.abs(lap).mean() * 1e3)


def generate(endpoint: str, model: str, prompt: str, size: int, steps: int, seed: int) -> tuple[Image.Image, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image"],
        "extra_body": {
            "height": size,
            "width": size,
            "num_inference_steps": steps,
            "guidance_scale": 1.0,
            "seed": seed,
        },
    }
    req = urllib.request.Request(
        f"{endpoint}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        payload = json.loads(resp.read().decode())
    elapsed = time.time() - started
    url = payload["choices"][0]["message"]["content"][0]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))), elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8091")
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--pe", required=True, help="PE 结果 JSON（{name: {raw, pe}}）")
    ap.add_argument("--outdir", required=True)
    ap.add_argument(
        "--mode",
        choices=("raw", "pe", "fast"),
        required=True,
        help="raw=原始prompt/官方配置；pe=PE后prompt/官方配置；fast=原始prompt/加速档",
    )
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=None, help="默认 raw/pe=12，fast=8")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    steps = args.steps if args.steps is not None else (8 if args.mode == "fast" else 12)
    cases = json.loads(Path(args.cases).read_text())
    pe = json.loads(Path(args.pe).read_text())
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = {}
    for name in pe:
        prompt = pe[name]["pe"] if args.mode == "pe" else cases[name]["prompt"]
        img, elapsed = generate(args.endpoint, args.model, prompt, args.size, steps, args.seed)
        path = outdir / f"{args.mode}_{name}.png"
        img.save(path)
        s = sharpness(img)
        rows[name] = {"seconds": round(elapsed, 1), "sharpness": round(s, 2)}
        print(f"  {name:26s} {elapsed:6.1f}s  锐度 {s:6.2f}  -> {path.name}")

    means = {k: round(float(np.mean([v[k] for v in rows.values()])), 2) for k in ("seconds", "sharpness")}
    (outdir / f"{args.mode}_summary.json").write_text(
        json.dumps({"mode": args.mode, "steps": steps, "size": args.size, "per_case": rows, "mean": means}, indent=1)
    )
    print(f"[{args.mode}] 平均 {means['seconds']}s，平均锐度 {means['sharpness']}")


if __name__ == "__main__":
    main()
