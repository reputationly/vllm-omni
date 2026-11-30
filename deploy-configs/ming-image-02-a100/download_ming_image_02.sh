#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# =============================================================================
# 下载 Ming-Image-0.2-Design 权重到 NFS（devm 管理节点上跑）。
#
# 沿用 download_qwen_image_21.sh 的方式：ModelScope 裸 HTTP + curl 并发 +
# 断点续传 + 按远端 manifest 逐文件「字节数 + sha256」自检。不依赖
# modelscope / huggingface_hub / pip（调试节点上不一定有），python3 只用 stdlib
# 取 manifest。
#
# ---- 这个仓里有什么（ModelScope manifest 实测，脚本启动时会重算一遍）--------
#   inclusionAI/Ming-Image-0.2-Design     41 文件 / 52.90 GB
#     mllm/        33.00 GB  7 分片  BailingMoeV2 AR 主干(20 层, 256 experts)
#                                    + Qwen2.5-VL 视觉塔(depth 32, hidden 1280)
#     transformer/ 12.31 GB  5 分片 Z-Image DiT：dim 3840 / 30 层 / 30 heads
#                                    16 通道 latent, axes_dims [32,48,48]
#     connector/    6.17 GB  2 分片 条件投影（Qwen2 28 层, hidden 1536）
#     vae/          0.25 GB  AutoencoderKLQwenImage（RGBA 4 通道, scaling 8.0064）
#     mlp/          0.13 GB  256 个可学习 image-query token + MLP
#     scheduler/ mllm/tokenizer* *.json  ~0
#     assets/       0.01 GB  模型卡的 webp 展示图（默认跳过，ASSETS=1 才下）
#
# ---- 与 0.1 的关系：架构完全不变，权重整包替换 -------------------------------
#   对比 inclusionAI/Ming-Image-0.1-Design，三个权重子仓的
#   *.safetensors.index.json 逐条比对结果：
#       mllm        15283 tensors / 7 分片 / total_size 34002250752   两边完全一致
#       transformer   519 tensors / 5 分片 / total_size 12309802112   两边完全一致
#       connector     338 tensors / 2 分片 / total_size  6174857216   两边完全一致
#   tensor 名、分片归属、总字节数零差异；config.json 与 transformer/vae/connector/
#   mlp/scheduler 的 config 也一字不差。也就是说 0.2 是 0.1 的「同架构续版」，
#   vllm-omni 里已有的 ming_image 管线可以**直接加载，不需要改代码**。
#   真正变化的只有采样产物（step9000 DMD 蒸馏权重），文件级差异只有 assets/
#   和 README/config 的字节。
#
# ---- 引擎侧对应关系 -----------------------------------------------------------
#   recipes/inclusionAI/Ming-Image.md      两阶段部署说明（0.1，0.2 同样适用）
#   vllm_omni/deploy/ming_image.yaml       stage0=MLLM(AR)  stage1=DiT 扩散
#   vllm_omni/model_executor/models/ming_image/checkpoint.py
#        stage0 会同时要 mllm/ 和同级的 mlp/ —— 这解释了为什么 mlp/ 必须下
#   docs 里记的推荐档位：2048×2048 默认、12 步、CFG 1.0、BF16、单卡 80 GiB
#
# ---- 用法（在 devm 上，先把脚本 scp 到 /root）--------------------------------
#   tmux new -s dl_ming02 -d 'bash /root/download_ming_image_02.sh'
#   tail -f /nfs-models/wuhanjisuan894/dl_ming_image_02.log
#
#   DEST=/your/models bash download_ming_image_02.sh   # 换目标根目录
#   CHECK_ONLY=1 bash download_ming_image_02.sh        # 只校验（大小+sha256）不下载
#   ASSETS=1     bash download_ming_image_02.sh        # 连模型卡 webp 一起下
#   JOBS=16      bash download_ming_image_02.sh        # 并发数（默认 8）
#   SKIP_SHA=1   bash download_ming_image_02.sh        # 下完只比字节数，跳过 sha256
#
# 中断后重跑自动续传（curl -C -）；已完整的文件按远端 manifest 的字节数逐个
# 比对后跳过 —— 大文件被截断才是真正的失败模式，只看「文件在不在」不够。
# =============================================================================
set -u

REPO="${REPO:-inclusionAI/Ming-Image-0.2-Design}"
MS_REVISION="${MS_REVISION:-master}"
MS_API="https://www.modelscope.cn/api/v1/models"

# ---- 自调用下载单元（xargs 并发时回调本脚本，必须放在最前）-------------------
# 参数: $1=远端相对路径  $2=期望字节数  $3=本地落点
#
# ModelScope 的 CDN 会在长连接上随机吐
#   curl: (92) HTTP/2 stream 0 was not closed cleanly: INTERNAL_ERROR
# 这是**传输中途**断，curl 自己的 --retry 不覆盖，所以外面套一层按字节数判定
# 的重试循环；同时强制 --http1.1，从源头躲开 HTTP/2 的 stream 复位。
fetch_one() {
  local path=$1 size=$2 out=$3
  local url="$MS_API/$REPO/repo?Revision=$MS_REVISION&FilePath=$path"
  local attempt have rc

  mkdir -p "$(dirname "$out")"
  for attempt in 1 2 3 4 5 6; do
    have=0
    [ -f "$out" ] && have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    [ "$have" = "$size" ] && return 0
    if [ "$have" -gt "$size" ]; then
      echo "  !! 本地比远端大（$have > $size），删除重下: $path"
      rm -f "$out"; have=0
    fi
    [ "$attempt" -gt 1 ] && sleep $((attempt * 5))

    if [ "$have" -gt 0 ]; then
      curl -sS -fL --http1.1 -C - --retry 5 --retry-delay 5 --retry-connrefused \
        --connect-timeout 30 --speed-time 120 --speed-limit 10240 -o "$out" "$url"
      rc=$?
      # 服务端不认 Range 时 curl 报 33，此时只能整文件重下
      [ "$rc" = "33" ] && { echo "  !! 服务端拒绝续传，整文件重下: $path"; rm -f "$out"; }
    else
      curl -sS -fL --http1.1 --retry 5 --retry-delay 5 --retry-connrefused \
        --connect-timeout 30 --speed-time 120 --speed-limit 10240 -o "$out" "$url"
      rc=$?
    fi
    [ "$rc" = "0" ] || echo "  .. 第 $attempt 次中断(curl=$rc)，续传: $path"
  done

  have=0
  [ -f "$out" ] && have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  [ "$have" = "$size" ]
}

if [ "${1:-}" = "--fetch-one" ]; then
  shift
  fetch_one "$@" || { echo "  !! 下载失败: $1"; exit 1; }
  exit 0
fi

# 统一用 /nfs-models 这条真路径。/nfs-data/models 是同一个 NFS 共享
# (100.125.40.2:/share-LLM) 的另一个入口——dev/inode 完全相同，不是两份数据——
# 但已弃用，新东西一律往 /nfs-models 写，加载权重也走这条路径。
DEST="${DEST:-/nfs-models/wuhanjisuan894/models}"
# 仓库与落地目录名分开配：同一个脚本也用来拉 0.1-Design-Layer（65.2 GB）等兄弟仓。
SUBDIR="${SUBDIR:-Ming-Image-0.2-Design}"
SLUG="${SLUG:-ming_image_02}"
TARGET="$DEST/$SUBDIR"
LOG="${LOG:-$(dirname "$DEST")/dl_${SLUG}.log}"
CHECK_ONLY="${CHECK_ONLY:-0}"
ASSETS="${ASSETS:-0}"
SKIP_SHA="${SKIP_SHA:-0}"
JOBS="${JOBS:-8}"
MIN_FREE_GB="${MIN_FREE_GB:-70}"

mkdir -p "$TARGET" "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

# 同一个目标上并行跑两份会让两个 curl 写同一个文件，直接下出坏权重。
# 锁文件放 NFS（跟日志同级），跨节点也拦得住。
LOCK="$(dirname "$LOG")/.dl_${SLUG}.lock"
if command -v flock >/dev/null 2>&1 && [ "$CHECK_ONLY" != "1" ]; then
  exec 9>"$LOCK"
  flock -n 9 || {
    echo "!! 已经有一个下载在跑（锁: $LOCK）。"
    echo "   等它结束，或先 tmux kill-session -t dl_ming02 再重跑；两份同时写同一目录会下出坏文件。"
    exit 4
  }
fi
FAILED=""
PLANDIR="$(mktemp -d)"
trap 'rm -rf "$PLANDIR"' EXIT

echo "==== [$(date +%T)] 目标=$TARGET | 并发=$JOBS | ASSETS=$ASSETS"
echo "     主源=ModelScope（HF 新权重走 Xet CDN，国内拉不动）| 仓库=$REPO@$MS_REVISION"
echo "     注：0.2 与 0.1 权重子仓 index.json 逐条一致，引擎侧 ming_image 管线可直接加载"

# ---- 取远端 manifest：输出 "字节数<TAB>sha256<TAB>相对路径" -------------------
MS_REVISION="$MS_REVISION" python3 - "$REPO" "$MS_API" "$ASSETS" <<'PY' > "$PLANDIR/plan"
import json, os, sys, urllib.request

repo, api, want_assets = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
rev = os.environ.get("MS_REVISION", "master")
req = urllib.request.Request(
    f"{api}/{repo}/repo/files?Revision={rev}&Recursive=True",
    headers={"User-Agent": "curl/8"},
)
try:
    with urllib.request.urlopen(req, timeout=60) as handle:
        data = json.loads(handle.read().decode())
    entries = [f for f in data["Data"]["Files"] if f["Type"] != "tree"]
except Exception as exc:
    print(f"取不到 manifest（{repo}）: {type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(2)
if not entries:
    print(f"manifest 为空（{repo}）", file=sys.stderr)
    sys.exit(2)

kept, skipped = [], 0
for f in entries:
    path = f["Path"]
    if not want_assets and path.startswith("assets/"):
        skipped += 1
        continue
    kept.append((f["Size"], f.get("Sha256") or "", path))

for size, sha, path in sorted(kept, key=lambda x: x[2]):
    print(f"{size}\t{sha}\t{path}")
print(f"  {repo}: {len(kept)} 文件 / {sum(k[0] for k in kept) / 1e9:.2f} GB"
      + (f"（跳过 assets/ {skipped} 个）" if skipped else ""), file=sys.stderr)
PY

if [ ! -s "$PLANDIR/plan" ]; then
  echo "!! manifest 取不到或为空，退出（网络问题？重跑本脚本即可）"
  exit 2
fi

TOTAL=$(awk -F'\t' '{s+=$1} END{printf "%.2f", s/1e9}' "$PLANDIR/plan")
NFILES=$(wc -l < "$PLANDIR/plan")
echo ""
echo "==== 本次计划 $NFILES 个文件 / ${TOTAL} GB → $TARGET"

# ---- 完整性自检：逐文件比字节数，再按 manifest 的 sha256 复核 -----------------
# 参数: $1=size|sha  （sha 模式只对字节数已对的文件做，避免对半截文件白算哈希）
verify() {
  local mode=${1:-size}
  if [ "$mode" = "size" ]; then
    python3 - "$PLANDIR/plan" "$TARGET" <<'PY'
import os, sys
plan, target = sys.argv[1], sys.argv[2]
missing, short, want, have = 0, 0, 0, 0
for line in open(plan, encoding="utf-8"):
    size, sha, path = line.rstrip("\n").split("\t")
    size = int(size)
    want += size
    local = os.path.join(target, path)
    if not os.path.isfile(local):
        if missing < 8:
            print(f"  -- 缺失: {path}")
        missing += 1
        continue
    got = os.path.getsize(local)
    have += got
    if got != size:
        if short < 8:
            print(f"  -- 大小不符: {path}  本地 {got} != 远端 {size}")
        short += 1
print(f"  本地 {have/1e9:.2f} GB / 计划 {want/1e9:.2f} GB")
if missing > 8:
    print(f"  -- ...还有 {missing - 8} 个缺失")
sys.exit(0 if (missing == 0 and short == 0) else 1)
PY
  else
    # 并行算 sha256；只在全部字节数对齐后调用
    # shellcheck disable=SC2016  # $1/$2/$3 是内层 bash -c 的位置参数，不是本层变量
    awk -F'\t' -v target="$TARGET" '{printf "%s\0%s\0%s\0", $2, $1, target "/" $3}' "$PLANDIR/plan" \
      | xargs -0 -n3 -P "$JOBS" bash -c '
          want=$1; size=$2; file=$3
          [ -z "$want" ] && exit 0
          got=$(sha256sum "$file" 2>/dev/null | cut -d" " -f1)
          if [ "$got" != "$want" ]; then echo "  !! sha256 不符: ${file##*/}  本地 $got != 远端 $want"; exit 1; fi' _ \
      || return 1
    echo "  ✓ 全部 sha256 与 manifest 一致"
  fi
}

if [ "$CHECK_ONLY" = "1" ]; then
  echo ""
  echo ">>> CHECK_ONLY，只校验："
  verify size || { echo "  !! 字节数不齐，去掉 CHECK_ONLY 重跑即可续传"; exit 1; }
  if [ "$SKIP_SHA" != "1" ]; then
    verify sha || { echo "  !! sha256 有出入，重跑本脚本会重下不匹配的文件"; exit 1; }
  fi
  echo "  ✓ 完整"
  exit 0
fi

if verify size >/dev/null 2>&1; then
  echo "  == 字节数已齐，跳过下载"
else
  avail_gb=$(df -BG --output=avail "$DEST" 2>/dev/null | tail -1 | tr -dc '0-9')
  NEED_GB=$(awk -F'\t' '{s+=$1} END{printf "%d", s/1073741824 + 5}' "$PLANDIR/plan")
  [ "${MIN_FREE_GB}" -lt "${NEED_GB}" ] && MIN_FREE_GB="$NEED_GB"
  if [ "${avail_gb:-0}" -lt "$MIN_FREE_GB" ]; then
    echo "!! $DEST 只剩 ${avail_gb:-?} GiB，本次至少要 ${MIN_FREE_GB} GiB"
    exit 3
  fi

  # ---- 实时聚合速度监视器 ----
  # 用 find -printf %s 累加而不是 du -sb：du 在 NFS 上会报假值（块预分配），
  # 拿它测速会看到虚高的瞬时带宽。
  size_now() {
    find "$TARGET" -type f -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{printf "%d", s}'
  }
  mon(){
    local base prev prevt now nowt
    base=$(size_now); prev=$base; prevt=$(date +%s)
    while true; do
      sleep 20
      now=$(size_now); nowt=$(date +%s)
      awk -v b="$base" -v p="$prev" -v n="$now" -v dt="$((nowt-prevt))" -v ts="$(date +%T)" 'BEGIN{
        if(dt<=0)dt=1; printf "[%s] ▼ 本次已下 %.1f GB | 当前 %.0f MB/s\n", ts, (n-b)/1073741824, (n-p)/dt/1048576 }'
      prev=$now; prevt=$nowt
    done
  }
  mon & MON=$!
  trap 'kill $MON 2>/dev/null || true; rm -rf "$PLANDIR"' EXIT

  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  echo ""
  echo ">>> [$(date +%T)] 开始拉 $REPO → $TARGET"
  awk -F'\t' -v target="$TARGET" \
    '{printf "%s\0%s\0%s/%s\0", $3, $1, target, $3}' "$PLANDIR/plan" \
    | xargs -0 -n3 -P "$JOBS" bash "$SELF" --fetch-one || FAILED="fetch"

  kill "$MON" 2>/dev/null || true
fi

echo ""
echo "==== [$(date +%T)] 完整性自检 ===="
verify size || FAILED="incomplete"
if [ -z "$FAILED" ] && [ "$SKIP_SHA" != "1" ]; then
  echo ""
  echo ">>> 复核 sha256（$JOBS 并发，${TOTAL} GB 在 NFS 上要几分钟）"
  verify sha || FAILED="sha256-mismatch"
fi

echo ""
du -sh "$TARGET" 2>/dev/null

if [ -n "$FAILED" ]; then
  echo ""
  echo "!! 下载或校验未通过: $FAILED"
  echo "   直接重跑本脚本，已完成的文件按字节数跳过、半截的续传；只想复检用 CHECK_ONLY=1。"
  echo "   若坏的是 sha256：删掉对应文件再重跑，别指望续传能修好内容错误。"
  exit 1
fi

cat <<EOF

==== 全部成功 ====
权重在 $TARGET

自检（不用起服务）：
  python3 -c "import json;c=json.load(open('$TARGET/config.json'));print(c['model_type'], c['mlp_depth'])"
  python3 -c "import json;c=json.load(open('$TARGET/transformer/config.json'));print(c['n_layers'], c['dim'], c['in_channels'])"
  python3 -c "import json;c=json.load(open('$TARGET/mlp/config.json'));print(c['selected_hidden_states_layers'])"
  # 期望：bailingmm_moe_v2_lite 2 / 30 3840 16 / [5, 12, 20]

怎么跑（两阶段，stage0 和 stage1 各占一张卡）：
  vllm serve $TARGET --omni --deploy-config vllm_omni/deploy/ming_image.yaml --port 8091
  # devm 集群 A100-40G 上实测可跑（见 docs/实验报告/vLLM-Omni-Ming-Image-0.2-Design-A100-40G-接入实测.md）：
  #   · stage0 背 34 GB 的 mllm 权重，上游 yaml 的 gpu_memory_utilization=0.55
  #     （≈22 GB）装不下，必须提到 0.95（≈38.9 GB）；
  #   · stage1 transformer+connector+vae ≈17.5 GiB，1024² 峰值 17.3 GB、2048² 峰值 37.3 GB；
  #   · 引擎侧还有两个 bug 要先补（管线判别 / 编译开关），否则起不来。

curl 冒烟（t2i，12 步 / CFG 1.0 是官方推荐档）：
  curl -s http://127.0.0.1:8091/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -d '{"model":"$TARGET","messages":[{"role":"user","content":"A clean editorial botanical poster"}],
         "modalities":["image"],
         "extra_body":{"height":1024,"width":1024,"num_inference_steps":12,"guidance_scale":1.0,"seed":42}}' \\
    | python3 -c "import base64,json,sys;open('ming02_smoke.png','wb').write(base64.b64decode(json.load(sys.stdin)['choices'][0]['message']['content'][0]['image_url']['url'].split(',')[1]))"
EOF
