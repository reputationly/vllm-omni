#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# =============================================================================
# Ming-Image-0.2-Design 在 devm 集群 A100-40G 上的连通性验证 / 服务启动脚本。
#
# 用法（在任意空闲计算节点上，建议 gpu5 / gpu9）：
#   bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh server   # 起服务（后台上报日志）
#   bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh smoke    # t2i 冒烟
#   bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh logs     # 看服务日志
#   bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh stop     # 停容器
# =============================================================================
set -u

# 固定到具体 tag：`:arm64-a100-latest` 会随每次重建漂移，导致同一个脚本在不同时间
# 跑到不同镜像上。需要换镜像时显式传 IMG=<repo>:<tag>。
IMG="${IMG:-crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-20261206-0207-3b294033}"
M="${M:-/nfs-models/wuhanjisuan894/models/Ming-Image-0.2-Design}"
YAML="${YAML:-/nfs-models/wuhanjisuan894/ming02/ming_image_a100.yaml}"
NAME="${NAME:-ming02}"
PORT="${PORT:-8091}"
GPUS="${GPUS:-0,1}"
OUT="${OUT:-/nfs-models/wuhanjisuan894/ming02}"
# 外挂补丁：把改过的源码只读挂到镜像里的同名文件上，镜像本身不动。
# 两个文件的作用见 PATCH_NOTES（data.py 管线判别 / ming_image/pipeline.py 编译逃生开关）。
PATCH="${PATCH:-$OUT/patch}"
SITE=/usr/local/lib/python3.12/dist-packages/vllm_omni

case "${1:-server}" in
  server)
    mkdir -p "$OUT"
    docker rm -f "$NAME" >/dev/null 2>&1
    # 只挂实际存在的补丁文件，缺哪个就跳过哪个（方便分阶段验证）
    MOUNTS=()
    for rel in \
      "diffusion/data.py" \
      "diffusion/models/ming_image/pipeline.py" \
      "entrypoints/openai/serving_chat.py" \
      "entrypoints/openai/api_server.py" \
      "engine/orchestrator.py" \
      "model_executor/stage_input_processors/ming_image.py"; do
      [ -f "$PATCH/vllm_omni/$rel" ] && MOUNTS+=("$PATCH/vllm_omni/$rel:$SITE/$rel:ro")
    done
    echo "外挂补丁 ${#MOUNTS[@]} 个"
    MOUNT_ARGS=()
    for mount in "${MOUNTS[@]}"; do
      MOUNT_ARGS+=(-v "$mount")
    done
    docker run -d --name "$NAME" \
      --gpus "\"device=$GPUS\"" \
      --network host --ipc host \
      --shm-size 16g \
      -v /nfs-models:/nfs-models:ro \
      -v "$OUT":/ming02 \
      "${MOUNT_ARGS[@]}" \
      -e HF_HUB_OFFLINE=1 \
      -e VLLM_LOGGING_LEVEL=INFO \
      "$IMG" \
      vllm serve "$M" --omni --deploy-config "$YAML" --port "$PORT" \
      > /dev/null 2>&1
    sleep 3
    docker ps --filter "name=$NAME" --format '{{.Names}} {{.Status}}'
    echo "日志: docker logs -f $NAME"
    ;;

  smoke)
    mkdir -p "$OUT"
    python3 - "$M" "$PORT" "$OUT" <<'PY'
import base64, json, sys, time, urllib.request

model, port, out = sys.argv[1], sys.argv[2], sys.argv[3]
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "A clean editorial botanical poster"}],
    "modalities": ["image"],
    "extra_body": {
        "height": 1024, "width": 1024,
        "num_inference_steps": 12, "guidance_scale": 1.0, "seed": 42,
    },
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        body = json.loads(r.read().decode())
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}: {e.read().decode()[:2000]}")
    sys.exit(1)
dt = time.time() - t0
url = body["choices"][0]["message"]["content"][0]["image_url"]["url"]
img = base64.b64decode(url.split(",", 1)[1])
path = f"{out}/ming02_t2i_smoke.png"
open(path, "wb").write(img)
print(f"OK  {dt:.1f}s  {len(img)} bytes -> {path}")
PY
    ;;

  logs)   docker logs --tail "${2:-80}" "$NAME" 2>&1 ;;
  stop)   docker rm -f "$NAME" ;;
  *)      echo "未知子命令: $1（server|smoke|logs|stop）"; exit 2 ;;
esac
