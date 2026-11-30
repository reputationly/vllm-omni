#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""把 ling-ui-design skill 的请求翻译到 vLLM-Omni 的 /v1/chat/completions。

为什么需要这一层
----------------
inclusionAI 的 `ling-ui-design` skill 认的是 Novita 那套 OpenAI 风格图像 API：

    POST {base}/images/generations   JSON:  model, prompt, output_format,
                                           response_format, enable_thinking
    POST {base}/images/edits         multipart: model, prompt, size,
                                           images[]（字段名 "image"）, output_format,
                                           response_format, use_pe, get_assets,
                                           num_inference_steps, seed, num_layers, stream

我们的 vLLM-Omni 部署这两条路由的契约不一样，实测差异：

  /v1/images/edits  **走不通**（引擎 bug）：
      该路由把输入图塞进 multi_modal_data["image"]，绕过了 model_extras 里的
      image_to_image_prompt_builder；而 Ming-Image 的 i2i 需要 multi_modal_data["img2img"]，
      于是报 "multi_modal_data['img2img'] is empty but multi_modal_uuids['img2img'] is missing"（500）。
      reference_image 字段也不被当作主图（422 "Field 'image' or 'url' is required"）。
      —— 只有 /v1/chat/completions 这条路径把参考图正确接到 img2img（实测可用）。

  /v1/images/generations  字段差异：
      不认 enable_thinking / use_pe / get_assets；response_format 只支持 b64_json；
      层数参数叫 layers，skill 传的是 num_layers。

所以这一层做三件事：
  1. 路由翻译：/images/* → /v1/chat/completions（带 modalities=["image"]）
  2. 字段翻译：num_layers→num_layers(extra_body)，size 字符串→height/width，
     guidance_scale 按变体给默认值（Design 1.0 / Layer 2.0）
  3. 响应翻译：把返回的 N 张图包成 {"data":[{"b64_json":...}, ...]}
     —— skill 的 item_bytes() 优先读 b64_json，所以它要 url 也给 b64_json 都能吃

用法
----
    UPSTREAM_DESIGN=http://127.0.0.1:8093 \
    UPSTREAM_LAYER=http://127.0.0.1:8091 \
    ADAPTER_PORT=8090 \
    python3 ling_ui_adapter.py

然后在 skill 侧：
    export LING_UI_DESIGN_API_BASE=http://<host>:8090/v1
    export LING_UI_DESIGN_API_KEY=local-noauth     # skill 强制要求有个值，我们这层不校验
    export LING_UI_DESIGN_IMAGE_MODEL=<Design 的模型路径>
    export LING_UI_DESIGN_DECOMPOSE_MODEL=<Layer 的模型路径>
"""

from __future__ import annotations

import os
from typing import Any

import pybase64 as base64
import regex as re
import requests
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

# skill 默认传 Novita 的模型 ID（ming-image-0.1-design / ...-design-layer），
# 我们的 vLLM 只认自己启动时的模型路径/别名，所以这里做一次映射。
# 也可以反过来在 skill 侧设 LING_UI_DESIGN_IMAGE_MODEL / ..._DECOMPOSE_MODEL，
# 但把映射放这层，skill 侧就只需要改 API base 一个变量。
MODEL_DESIGN = os.environ.get("MODEL_DESIGN", "")
MODEL_LAYER = os.environ.get("MODEL_LAYER", "")

UPSTREAM_DESIGN = os.environ.get("UPSTREAM_DESIGN", "http://127.0.0.1:8093")
UPSTREAM_LAYER = os.environ.get("UPSTREAM_LAYER", "http://127.0.0.1:8091")
ADAPTER_PORT = int(os.environ.get("ADAPTER_PORT", "8090"))
UPSTREAM_TIMEOUT = float(os.environ.get("UPSTREAM_TIMEOUT", "1800"))

app = FastAPI(title="ling-ui-design -> vLLM-Omni adapter")

_SIZE_ALIASES = {"512": (512, 512), "1k": (1024, 1024), "2k": (2048, 2048)}

# size="auto" 时按输入图尺寸出图。但层分解的显存 ≈ 层数 × 分辨率，
# 2K 输入 + 4 层在 40 GB 卡上直接 OOM（实测 stage-1 要 38 GiB 还是不够）。
# 所以 auto 模式下把长边压到 AUTO_SIZE_CAP，等比缩放并保持 16 对齐。
# 显式传 size=2k 时按用户要求来（会 OOM 就是硬件不够，不偷偷改）。
AUTO_SIZE_CAP = int(os.environ.get("AUTO_SIZE_CAP", "1024"))


def _map_model(model: str, *, needs_image: bool) -> str:
    """把 skill 的模型 ID 映射成本部署实际服务的模型名。"""
    name = (model or "").lower()
    if "layer" in name:
        return MODEL_LAYER or model
    if "design" in name:
        return MODEL_DESIGN or model
    return (MODEL_LAYER if needs_image else MODEL_DESIGN) or model


def _pick_upstream(model: str, *, needs_image: bool) -> str:
    """按模型名里的 "layer" 选上游，选不出来就按有没有输入图来判。"""
    if "layer" in (model or "").lower():
        return UPSTREAM_LAYER
    if "design" in (model or "").lower():
        return UPSTREAM_DESIGN
    return UPSTREAM_LAYER if needs_image else UPSTREAM_DESIGN


def _resolve_size(raw: str | None, pil_size: tuple[int, int] | None) -> tuple[int, int]:
    """size: "auto" | "512" | "1k" | "2k" | "WxH"  -> (width, height)，且对齐到 16。"""
    value = (raw or "auto").strip().lower()
    if value in _SIZE_ALIASES:
        width, height = _SIZE_ALIASES[value]
    elif value != "auto" and "x" in value:
        width, height = (int(part) for part in value.split("x", 1))
    elif pil_size is not None:
        width, height = pil_size
        if value == "auto" and AUTO_SIZE_CAP > 0 and max(width, height) > AUTO_SIZE_CAP:
            scale = AUTO_SIZE_CAP / max(width, height)
            width, height = int(width * scale), int(height * scale)
    else:
        width, height = 1024, 1024
    return max(16, width // 16 * 16), max(16, height // 16 * 16)


def _chat_payload(
    *,
    model: str,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    num_layers: int,
    image_b64: str | None,
) -> dict[str, Any]:
    text = prompt
    content: Any = text
    if image_b64 is not None:
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": text},
        ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["image"],
        "extra_body": {
            "height": height,
            "width": width,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "num_layers": num_layers,
        },
    }


def _images_from_chat(body: dict[str, Any]) -> list[str]:
    """把 chat/completions 的返回摊平成 base64 列表（合成图在前，图层在后）。"""
    items = body.get("choices", [{}])[0].get("message", {}).get("content")
    if not isinstance(items, list):
        items = [items]
    out: list[str] = []
    for item in items:
        url = item.get("image_url", {}).get("url") if isinstance(item, dict) else None
        if isinstance(url, str) and "," in url:
            out.append(url.split(",", 1)[1])
    return out


def _fail(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "code": status}})


def _post_chat(upstream: str, payload: dict[str, Any], *, drop_first: bool = False) -> JSONResponse:
    try:
        resp = requests.post(f"{upstream}/v1/chat/completions", json=payload, timeout=UPSTREAM_TIMEOUT)
    except requests.RequestException as exc:
        return _fail(502, f"upstream unreachable: {type(exc).__name__}")
    if resp.status_code >= 400:
        return _fail(resp.status_code, resp.text[:800])
    images = _images_from_chat(resp.json())
    if not images:
        return _fail(502, "upstream returned no images")
    if drop_first:
        # Ming-Image 的层分解返回 N+1 张：第 0 张是重构出的合成图，后面才是 N 个图层。
        # 而 skill 的 decompose_layers.py 会拿 image_items() 全部当图层，并用
        # validate_layers(len == args.layers) 校验 —— 多一张就会把合成图当成 Layer 1，
        # 角色整体错位（text/image/container/background 全部偏移）。
        # 所以这里替它把合成图去掉。
        images = images[1:]
        if not images:
            return _fail(502, "upstream returned only the composite frame")
    return JSONResponse({"data": [{"b64_json": b64} for b64 in images]})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/images/generations")
async def generations(request: Request) -> JSONResponse:
    payload = await request.json()
    model = payload.get("model") or os.environ.get("DEFAULT_DESIGN_MODEL", "")
    prompt = payload.get("prompt") or ""
    if not prompt:
        return _fail(400, "'prompt' is required")
    # skill 只给 prompt，不给尺寸；沿用官方推荐的 1024²（2K 请自行改 _SIZE_ALIASES 默认）。
    width, height = _resolve_size(payload.get("size"), None)
    chat = _chat_payload(
        model=_map_model(model, needs_image=False),
        prompt=prompt,
        width=width,
        height=height,
        steps=int(payload.get("num_inference_steps") or 12),
        guidance_scale=float(payload.get("guidance_scale") or 1.0),
        seed=int(payload.get("seed") or 42),
        num_layers=1,
        image_b64=None,
    )
    return _post_chat(_pick_upstream(model, needs_image=False), chat)


@app.post("/v1/images/edits")
async def edits(
    model: str = Form(""),
    prompt: str = Form(""),
    size: str = Form("auto"),
    num_layers: str = Form("4"),
    num_inference_steps: str = Form("12"),
    seed: str = Form("42"),
    guidance_scale: str = Form(""),
    image: list[UploadFile] = File(default=[]),
    use_pe: str = Form("true"),
    get_assets: str = Form("true"),
    response_format: str = Form("url"),
    output_format: str = Form("png"),
) -> JSONResponse:
    # use_pe / get_assets / response_format / output_format 我们对不上：
    #   - use_pe: 我们没接服务端 prompt 改写，直接忽略（提示词要自己写好）
    #   - get_assets: 没有素材候选抽取，返回里不带 assets 即可（skill 当空处理）
    #   - response_format: skill 的 item_bytes() 优先读 b64_json，所以一律给 b64_json
    del use_pe, get_assets, response_format, output_format
    if not prompt:
        return _fail(400, "'prompt' is required")
    if not image:
        return _fail(400, "at least one 'image' part is required")
    raw = await image[0].read()
    image_b64 = base64.b64encode(raw).decode("ascii")
    try:
        pil_size = _png_size(raw)
    except Exception:
        pil_size = None
    width, height = _resolve_size(size, pil_size)
    layers = num_layers
    match = re.search(r"number of layers:\s*(\d+)", prompt, re.IGNORECASE)
    if match:
        # 官方约定：prompt 里声明的层数优先于参数
        layers = match.group(1)
    chat = _chat_payload(
        model=_map_model(model, needs_image=True),
        prompt=prompt,
        width=width,
        height=height,
        steps=int(num_inference_steps or 12),
        guidance_scale=float(guidance_scale) if guidance_scale else 2.0,
        seed=int(seed or 42),
        num_layers=int(layers or 4),
        image_b64=image_b64,
    )
    return _post_chat(_pick_upstream(model, needs_image=True), chat, drop_first=True)


def _png_size(raw: bytes) -> tuple[int, int]:
    """零依赖读 PNG/JPEG 尺寸，避免为了 size=auto 引入 Pillow。"""
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        import struct

        width, height = struct.unpack(">II", raw[16:24])
        return width, height
    if raw[:2] == b"\xff\xd8":
        index = 2
        while index + 9 < len(raw):
            if raw[index] != 0xFF:
                index += 1
                continue
            marker = raw[index + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height = int.from_bytes(raw[index + 5 : index + 7], "big")
                width = int.from_bytes(raw[index + 7 : index + 9], "big")
                return width, height
            index += 2 + int.from_bytes(raw[index + 2 : index + 4], "big")
    raise ValueError("unsupported image header")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=ADAPTER_PORT, log_level="info")
