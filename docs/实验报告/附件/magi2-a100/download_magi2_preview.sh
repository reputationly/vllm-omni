#!/usr/bin/env bash
# =============================================================================
# 下载 sand-ai/MAGI-2-preview 到 NFS（vLLM-Omni Magi2Pipeline 用）。
#
# 沿用 download_longcat_video_avatar_16.sh / download_relayvsr_x2.sh 的套路：
# ModelScope 国内主源 → hf-mirror 回退，实时测速 + 断点续传 + 失败追踪 +
# 逐文件字节数/sha256 校验。只写一个新目录，不碰已有模型。
#
# ⚠️ 不依赖 modelscope / huggingface_hub 两个包：用 ModelScope 裸 HTTP 接口
#    + curl 并发拉取，python3 只用 stdlib 取 manifest。
#
# ---- 体积（ModelScope 声明值） -------------------------------------------------
#   preview/                 228.11 GB  57 文件  Preview DiT，56 分片 + index
#   text_encoder/             55.59 GB  20 文件  Qwen3.5-27B
#   refiner/                  13.48 GB   4 文件  1080p refiner（REFINER=1 才下）
#   stable-audio-open-1.0/     4.85 GB   3 文件  音频 VAE
#   vae/                       2.82 GB   1 文件  Wan2.2 VAE
#   turbo_vae/                 1.87 GB   2 文件  蒸馏 VAE 解码器
#   根目录 (.gitattributes/README/configuration.json)          ~0
#   默认（REFINER=0）约 293.24 GB；REFINER=1 共 306.72 GB
#
# ---- vLLM-Omni 契约 ----------------------------------------------------------
#   Magi2Pipeline 只支持 272p/540p，refiner 不在集成范围内
#   （pipeline_magi2.py:85-96 的 _REQUIRED_CHECKPOINT_PATHS 不含 refiner/）。
#   因此默认不下 refiner；等真要跑官方 1080p 镜像时 REFINER=1 补下即可。
#
# ---- 校验 ---------------------------------------------------------------------
#   1) 字节数 = ModelScope 仓库声明值（下载时逐文件硬校验）
#   2) sha256 = 仓库声明值（默认下完并行复核一遍；SKIP_SHA=1 可跳过）
#
# ---- 用法（管理节点 devm 或任意计算节点都行，脚本自己认路径）-----------------
#   tmux new -s dl_magi2 -d 'bash ~/download_magi2_preview.sh'
#   tail -f /nfs-data/models/dl_magi2_preview.log          # 计算节点
#   tail -f /nfs-models/wuhanjisuan894/models/dl_magi2_preview.log   # devm
#   MODE=verify bash download_magi2_preview.sh             # 只校验
#   REFINER=1 bash download_magi2_preview.sh               # 连 1080p refiner 一起下
#   中断后重跑本脚本会自动续传（.part + curl -C -），已完整的文件直接跳过。
# =============================================================================
set -u

# DEST 自动适配：计算节点 /nfs-data 是软链；manager(devm) 上那是空本地目录，用真身
DEST="${DEST:-$([ -d /nfs-data/models ] && echo /nfs-data/models || echo /nfs-models/wuhanjisuan894/models)}"
SUB="${SUB:-MAGI-2-preview}"
DIR="$DEST/$SUB"
LOG="${LOG:-$DEST/dl_magi2_preview.log}"
MODE="${MODE:-download}"        # download | verify
JOBS="${JOBS:-12}"
REFINER="${REFINER:-0}"         # 1 = 也下 refiner/（1080p 用，13.48 GB）
SKIP_SHA="${SKIP_SHA:-0}"

REPO="sand-ai/MAGI-2-preview"
MS_REV="${MS_REV:-master}"
HF_REV="${HF_REV:-main}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1

MANIFEST="$DEST/.magi2_manifest.tsv"
RESULTS="$DEST/.magi2_results.tsv"
FAILED=""

mkdir -p "$DEST" "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

echo "==== [$(date +%F' '%T)] MAGI-2-preview 下载开始"
echo "     目标根目录 : $DEST"
echo "     模型目录   : $DIR"
echo "     refiner    : REFINER=$REFINER"
echo "     并发=$JOBS  主源=ModelScope($MS_REV)  回退=hf-mirror($HF_REV)  MODE=$MODE"

# ---------------------------------------------------------------- 取 manifest
build_manifest() {
  rm -f "$MANIFEST"
  python3 - "$REPO" "$MANIFEST" "$REFINER" <<'PY' || return 1
import json, sys, urllib.request

repo, out, refiner = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
API = "https://modelscope.cn/api/v1/models/{}/repo/files?Recursive=true&Revision=master"

# 只保留 pipeline 真正读的子树；refiner/ 默认跳过
KEEP_PREFIXES = ("preview/", "text_encoder/", "vae/", "turbo_vae/", "stable-audio-open-1.0/")
ROOT_FILES = {".gitattributes", "README.md", "configuration.json"}


def keep(path: str) -> bool:
    if path in ROOT_FILES:
        return True
    if path.startswith("refiner/"):
        return refiner
    return path.startswith(KEEP_PREFIXES)


def manifest():
    for attempt in range(3):
        try:
            with urllib.request.urlopen(API.format(repo), timeout=120) as r:
                return json.load(r)["Data"]["Files"]
        except Exception as exc:                      # noqa: BLE001
            if attempt == 2:
                sys.exit(f"取 manifest 失败 {repo}: {exc}")
    return []


rows = []
for f in manifest():
    if f.get("Type") != "blob" or not keep(f["Path"]):
        continue
    rows.append((repo, f["Path"], int(f.get("Size") or 0), f.get("Sha256") or ""))

rows.sort(key=lambda r: r[1])
with open(out, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write("\t".join(map(str, r)) + "\n")

total = sum(r[2] for r in rows)
print(f"[manifest] {len(rows)} 个文件, 合计 {total / 1e9:.2f} GB ({total} B)")
for pref in KEEP_PREFIXES + (("refiner/",) if refiner else ()):
    sub = [r for r in rows if r[1].startswith(pref)]
    if sub:
        print(f"  - {pref:26s} {len(sub):3d} 文件, {sum(r[2] for r in sub) / 1e9:8.2f} GB")
PY
}

# 兼容 GNU/BSD 的取大小
fsize() { stat -c%s "$1" 2>/dev/null || stat -f%z "$1" 2>/dev/null || echo -1; }

# ---------------------------------------------------------------- 实时速度监视
mon() {
  local base prev prevt now nowt
  base=$(du -sb "$DIR" 2>/dev/null | awk '{print $1+0}')
  prev=$base; prevt=$(date +%s)
  while true; do
    sleep 15
    now=$(du -sb "$DIR" 2>/dev/null | awk '{print $1+0}')
    nowt=$(date +%s)
    awk -v b="$base" -v p="$prev" -v n="$now" -v dt="$(( nowt - prevt ))" -v ts="$(date +%T)" 'BEGIN{
      if (dt <= 0) dt = 1;
      printf "[%s] ▼ 已下 %.2f GB | %.0f MB/s | 目录总量 %.1f GB\n",
             ts, (n-b)/1073741824, (n-p)/dt/1048576, n/1073741824 }'
    prev=$now; prevt=$nowt
  done
}

# ---------------------------------------------------------------- 单文件下载
# $1=repo $2=path $3=size $4=sha256
dl_one() {
  local repo="$1" path="$2" size="$3" sha="$4"
  local final tmp url src cont got
  [ "$sha" = "-" ] && sha=""
  final="$DIR/$path"
  tmp="$final.part"
  mkdir -p "$(dirname "$final")"

  if [ -f "$final" ] && [ "$(fsize "$final")" = "$size" ]; then
    printf '%s\t%s\tSKIP\n' "$repo" "$path" >> "$RESULTS"
    return 0
  fi
  rm -f "$final"

  for attempt in 1 2 3; do
    for src in ms hf; do
      if [ "$src" = ms ]; then
        url="https://modelscope.cn/models/$repo/resolve/$MS_REV/$path"
      else
        url="https://hf-mirror.com/$repo/resolve/$HF_REV/$path"
      fi
      cont=""
      [ -s "$tmp" ] && cont="-C -"
      if curl -fL $cont \
            --retry 3 --retry-delay 5 --retry-all-errors \
            --connect-timeout 25 --speed-time 180 --speed-limit 20480 \
            --silent --show-error -o "$tmp" "$url"; then
        got=$(fsize "$tmp")
        if [ "$got" = "$size" ]; then
          if [ -n "$sha" ] && [ "$SKIP_SHA" != 1 ]; then
            if ! echo "$sha  $tmp" | sha256sum -c - >/dev/null 2>&1; then
              echo "  ✗ sha256 不符, 重下: $path"
              rm -f "$tmp"; continue
            fi
          fi
          mv -f "$tmp" "$final"
          printf '%s\t%s\tOK\n' "$repo" "$path" >> "$RESULTS"
          echo "  ✓ [$(date +%T)] $path  ($(awk -v b="$size" 'BEGIN{printf "%.2f", b/1073741824}') GB)"
          return 0
        fi
        echo "  ! $path 大小 $got != $size（$src, attempt $attempt），续传重试"
      else
        echo "  ! $path 下载失败（$src, attempt $attempt）：$( [ -s "$tmp" ] && fsize "$tmp" || echo 0 ) B 已落盘"
      fi
    done
    sleep $(( attempt * 5 ))
  done

  printf '%s\t%s\tFAIL\n' "$repo" "$path" >> "$RESULTS"
  echo "  ✗✗ 放弃: $path"
  return 1
}
export -f dl_one fsize
export RESULTS DIR MS_REV HF_REV SKIP_SHA

# ---------------------------------------------------------------- 校验
verify() {
  echo "==== [$(date +%T)] 校验（字节数 + sha256）"
  local rc=0 total_missing=0
  [ -f "$MANIFEST" ] || { echo "缺 manifest: $MANIFEST"; return 1; }

  while IFS=$'\t' read -r repo path size sha; do
    local final got
    final="$DIR/$path"
    if [ ! -f "$final" ]; then
      echo "  ✗ 缺文件: $path"
      rc=1; total_missing=$((total_missing + 1)); continue
    fi
    got=$(fsize "$final")
    if [ "$got" != "$size" ]; then
      echo "  ✗ 大小不符: $path 实际 $got / 期望 $size"
      rc=1
    fi
  done < "$MANIFEST"
  [ "$rc" -eq 0 ] && echo "  ✓ 全部 $(wc -l < "$MANIFEST") 个文件字节数一致（缺失 $total_missing 个）"

  if [ "$SKIP_SHA" = 1 ]; then
    echo "  (SKIP_SHA=1，跳过 sha256 复核)"
    return $rc
  fi
  local sha_list="$DEST/.magi2_sha.list"
  : > "$sha_list"
  while IFS=$'\t' read -r repo path size sha; do
    [ -n "$sha" ] || continue
    echo "$sha  $DIR/$path" >> "$sha_list"
  done < "$MANIFEST"
  local bad=0
  if [ -s "$sha_list" ]; then
    bad=$(xargs -a "$sha_list" -P "$JOBS" -n 2 sha256sum -c --quiet 2>/dev/null | grep -c 'FAILED' || true)
    if [ "$bad" = 0 ]; then
      echo "  ✓ sha256 全部与仓库声明一致（$(wc -l < "$sha_list") 个文件）"
    else
      echo "  ✗ sha256 有 $(( bad )) 个文件不符："
      xargs -a "$sha_list" -P "$JOBS" -n 2 sha256sum -c 2>/dev/null | grep 'FAILED' | head -20
      rc=1
    fi
  fi
  return $rc
}

# ================================================================ 主流程
if [ "$MODE" = verify ]; then
  verify; exit $?
fi

if [ "${REUSE_MANIFEST:-0}" = 1 ] && [ -s "$MANIFEST" ]; then
  echo "[manifest] 复用已有 $MANIFEST（$(wc -l < "$MANIFEST") 条，REUSE_MANIFEST=1）"
else
  build_manifest || { echo "manifest 构建失败，退出"; exit 2; }
fi

TOTAL=$(awk -F'\t' '{s+=$3} END{printf "%.2f", s/1e9}' "$MANIFEST")
echo "[$(date +%T)] 计划下载 $(wc -l < "$MANIFEST") 个文件，合计 ${TOTAL} GB"
mkdir -p "$DIR"
: > "$RESULTS"

mon & MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

# 先下小文件（json/index/tokenizer），再下大分片：中途挂掉也能尽快验证结构
awk -F'\t' '{print $3"\t"$1"\t"$2"\t"($4 == "" ? "-" : $4)}' "$MANIFEST" \
  | sort -n \
  | awk -F'\t' '{printf "%s %s %s %s\n", $2, $3, $1, $4}' \
  | xargs -P "$JOBS" -n 4 bash -c 'dl_one "$@"' _ || true

kill $MON 2>/dev/null || true

# ---- 小结
OKN=$(grep -c $'\tOK$' "$RESULTS" 2>/dev/null || true)
SKN=$(grep -c $'\tSKIP$' "$RESULTS" 2>/dev/null || true)
FAN=$(grep -c $'\tFAIL$' "$RESULTS" 2>/dev/null || true)
OKN=${OKN:-0}; SKN=${SKN:-0}; FAN=${FAN:-0}
echo "==== [$(date +%T)] 下载阶段结束：新下 $OKN / 跳过 $SKN / 失败 $FAN"
if [ "$FAN" != 0 ]; then
  grep $'\tFAIL$' "$RESULTS" | cut -f2 | sed 's/^/  ✗ /'
  FAILED=1
fi

verify || FAILED=1

echo "==== 结果"
du -sh "$DIR" 2>/dev/null
# vLLM-Omni Magi2Pipeline 的硬性要求（pipeline_magi2.py:88-96）
check() { if [ -e "$DIR/$1" ]; then printf '  ✓ %s\n' "$1"; else printf '  ✗ 缺失 %s\n' "$1"; FAILED=1; fi; }
check "preview/model.safetensors.index.json"
check "text_encoder/model.safetensors.index.json"
check "vae/Wan2.2_VAE.pth"
check "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"
check "turbo_vae/checkpoint.ckpt"
check "stable-audio-open-1.0/model_config.json"
check "stable-audio-open-1.0/model.safetensors"
[ "$REFINER" = 1 ] && check "refiner/model.safetensors.index.json"

if [ -n "$FAILED" ]; then
  echo "!! 有失败项，重跑本脚本会续传：bash $0"
  exit 1
fi

cat <<EOF
完成，全部校验通过。

权重位置：
  $DIR

下一步（272p 单步冒烟，4 卡 SP4 + DLO）：
  export MAGI2_CKPT_ROOT="$DIR"
  export CUDA_VISIBLE_DEVICES=0,1,2,3 MAGI2_FLASH_ATTN_VERSION=2
  python examples/offline_inference/text_to_video/text_to_video.py \\\\
    --model "\$MAGI2_CKPT_ROOT" --model-class-name Magi2Pipeline \\\\
    --prompt "A red fox walks through fresh snow." \\\\
    --height 256 --width 448 --num-frames 125 --num-inference-steps 1 --fps 12.5 \\\\
    --tensor-parallel-size 1 --ulysses-degree 4 \\\\
    --enable-distributed-layerwise-offload --dlo-no-use-allgather \\\\
    --extra-body '{"seconds":10,"resolution":"272p"}' \\\\
    --output magi2_272p_smoke.mp4
EOF
