#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# =============================================================================
# 下载 Video Rebirth 的 HyperFlow H3 权重到 NFS。
#
# 两个产物、两条完全不同的路，**别混为一谈**：
#
#   A) VideoRebirthAI/hyperflow            —— 官方 H3 底座上的 8 步 LoRA（2.80 GB）
#      316 个模块 / rank 256 / alpha 256（融合缩放 1.0）。**必须叠在官方未剪枝
#      底座上**，不能融进我们现网的 Pika / Singularity 剪枝 partition——S13P/S2P
#      已经证明跨底座乱融会让片更差（见 docs/MiniMax-H3-PikaFlex…2026-11-02.md）。
#      另外它不是"纯 LoRA"：632 个张量里有 4 个打向 endpoint_time_embedder，
#      而这个模块**在底座里不存在**，所以"离线烘成一份 partition"这条路走不通，
#      必须先在引擎里加 dual-time (t, r) 条件注入。
#
#   B) VideoRebirthAI/hyperflow-h3-flash   —— 剪枝+逐层低秩+INT8 的 14B transformer
#      不是 LoRA，是**换一个模型**：丢 3 个 block、102 个线性层逐层低秩、180 层
#      INT8 convrot、endpoint embedder。仓库只存压缩后的 transformer，共享组件
#      （文本编码器 / VAE / tokenizer / processor）不在这里——**我们本地已经有了，
#      见文末「底座」一节，不要重复下载那 90 GB**。
#
# 沿用 download_minimax_h3_turbo_lora.sh 的约定：国内源优先 -> hf-mirror 回退，
# 断点续传 + 失败追踪 + 逐字节 SHA-256 校验。用 curl/aria2c 而不是
# snapshot_download，原因与那份相同：snapshot_download 只保证"下完了"，一份被
# CDN 截断的 2.8 GB LoRA 烘进 62 GB 底座后，要到出片才发现。
#
# ⚠️ 2026-11-30 在管理节点实测：**huggingface.co 直连不通（HTTP 000）**，hf-mirror
#    通（HTTP 200）。所以源顺序是 魔搭 -> hf-mirror，没有第三档 HF 直连。
#
# ⚠️ 目录结构必须保留上游的 subfolder 名。Flash 的 config.json 里
#    auto_map = hyperflow_h3_flash_transformer.HyperFlowH3FlashTransformer3DModel，
#    运行时要 load_pipeline("t2va", subfolder="fl2va_int8_convrot")，把 shard 拍平
#    到一层会直接加载失败。所以清单第一列是**相对 DEST 的完整路径**（含 subfolder），
#    远端路径 = 去掉第一个路径分量。这条比 turbo 脚本的"平铺"多一层，是有意的。
#
# 用法（服务器上，先 scp 到 /root）：
#   tmux new -s dl_hyperflow -d 'bash /root/download_hyperflow_h3.sh'
#   tail -f /tmp/dl_hyperflow_h3.log
#
# 日志真身跟着 DEST 的父目录走，/tmp 里放一个固定名的软链：
#   计算节点（挂了 /nfs-data）  /nfs-data/dl_hyperflow_h3.log
#   管理节点（NFS 真路径）      /nfs-models/wuhanjisuan894/dl_hyperflow_h3.log
#
# 可覆盖：
#   SET=core     （默认）LoRA 全部 + Flash fl2va INT8          约 18.7 GB（15 文件）
#   SET=compare  加 Flash ref2va INT8（A/B 与 ref2va 链路用）  约 35.0 GB（23 文件）
#   SET=all      再加两份 BF16（重新量化 / 全精度对照用）      约 90.3 GB（39 文件）
#   SOURCE=modelscope / hf-mirror   强制单一源
#   DOWNLOADER=curl                 不用 aria2c
#   DEST=/your/models               换落地根目录
#
# 明确**不下**的（脚本里也写了原因）：
#   fl2va_gguf/ ref2va_gguf/（123 GB）        vLLM-Omni 不读 gguf，只有 ComfyUI /
#                                             Unsloth / stable-diffusion.cpp 能读
#   *_int8_convrot_comfyui/（32 GB 单文件）    ComfyUI 张量布局（int8_tensorwise +
#                                             convrot 层），我们的 partition/diffusers
#                                             加载器读不了
#
# 中断后重跑会自动断点续传，SHA-256 已对上的文件会被跳过。
# =============================================================================
set -u

# 计算节点通常挂载 /nfs-data；manager 节点使用 NFS 真路径。与 turbo 脚本一致。
DEST="${DEST:-$([ -d /nfs-data/models ] && echo /nfs-data/models || echo /nfs-models/wuhanjisuan894/models)}"
LOG="${LOG:-$(dirname "$DEST")/dl_hyperflow_h3.log}"

# 两个产物两个目录，沿用现有命名（MiniMax-H3-Turbo-LoRA / MiniMax-H3-Singularity-v2 那套
# "基座族-产物" 的形式）：
#   MiniMax-H3-HyperFlow-LoRA    上游原始 LoRA，烘焙的输入
#   MiniMax-H3-HyperFlow-Flash   上游压缩 transformer，按上游 subfolder 保留
LORA_DIR="MiniMax-H3-HyperFlow-LoRA"
FLASH_DIR="MiniMax-H3-HyperFlow-Flash"

# core    只下"能立刻开始干活"的部分：
#           - hyperflow LoRA（全部 5 个文件，含 LICENSE/NOTICE——底座许可证第三/五条
#             要求再分发时随附，别只拉 safetensors）
#           - fl2va_int8_convrot（Flash 的 fl2va 形态，t2va 与 fl2va 共用这一个）
# compare 加 ref2va_int8_convrot：ref2va 是另一半业务，且 A/B 要跟现网
#         Pika-H3-Flex-Ref2VA 对照，没有它做不了
# all     再加 fl2va_bf16 + ref2va_bf16。这两份**不是用来跑的**（卡片明确说生成请用
#         INT8/GGUF），用途只有两个：重新量化、以及在 INT8 convrot 于我们引擎跑不通时
#         退回我们自己的 weight_only 量化路线。55 GB，想清楚再拉
SET="${SET:-core}"
# auto = 魔搭 -> hf-mirror。管理节点实测 huggingface.co 直连不通，见文件头。
SOURCE="${SOURCE:-auto}"
# auto = 有 aria2c 就用它，否则 curl（与 turbo 脚本一致；aria2c 16 连接对付限速）
DOWNLOADER="${DOWNLOADER:-auto}"

mkdir -p "$DEST"
: > "$LOG"
ln -sfn "$LOG" /tmp/dl_hyperflow_h3.log

exec > >(tee -a "$LOG") 2>&1

echo "==== [$(date +%F' '%T)] HyperFlow H3 下载开始 ===="
echo "  DEST    = $DEST"
echo "  SET     = $SET"
echo "  SOURCE  = $SOURCE"
echo "  日志    = $LOG  (软链 /tmp/dl_hyperflow_h3.log)"

# ---------------------------------------------------------------------------
# 清单：相对DEST路径|sha256|字节数|HF仓库|魔搭仓库|档位
#
# sha256 全部取自魔搭 API（repo/files 的 Sha256 字段），并做了交叉验证：
#   - LoRA safetensors 的 sha256 与我直接 range 读 header 的 X-Linked-Etag 一致，
#     也与 hf-mirror 的 LFS oid 一致（三方核过）。
#   - Flash 各 shard 同样取自魔搭 API；下载后由本脚本逐字节复核。
# 仓库名两侧相同（VideoRebirthAI/hyperflow、VideoRebirthAI/hyperflow-h3-flash），
# 已用 hf-mirror API 确认两个仓都存在。
# ---------------------------------------------------------------------------
MANIFEST=$(cat <<'EOF'
MiniMax-H3-HyperFlow-LoRA/minimax_h3_hyperflow_8step_v1.0.safetensors|9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447|2795328008|VideoRebirthAI/hyperflow|VideoRebirthAI/hyperflow|core
MiniMax-H3-HyperFlow-LoRA/hyperflow.json|3657c5a6a5380432253fc7bbdd2fe12333b77f6630ec8b44bc989c836abca64c|259|VideoRebirthAI/hyperflow|VideoRebirthAI/hyperflow|core
MiniMax-H3-HyperFlow-LoRA/LICENSE|59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44|17604|VideoRebirthAI/hyperflow|VideoRebirthAI/hyperflow|core
MiniMax-H3-HyperFlow-LoRA/NOTICE|fb4f253d92c2316076b6be9737fa5fa05dd35acc3ffd484c5b173a4c7c7cf1d5|955|VideoRebirthAI/hyperflow|VideoRebirthAI/hyperflow|core
MiniMax-H3-HyperFlow-LoRA/README.md|cc24d7d8876e082976e0585197c47327ac20e75888c0e853385d9c382b14db97|14069|VideoRebirthAI/hyperflow|VideoRebirthAI/hyperflow|core
MiniMax-H3-HyperFlow-Flash/LICENSE|59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44|17604|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/NOTICE|bdcf9c5a7197e288823154078d9e8361c957ee03cf4fc31272275c0091fd239a|1593|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/README.md|a8431c5c9c313b39ef2b937444ecab887ed39528d519fddda8f31867f8826766|25579|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/config.json|d55cc61e77dbbb66cbe0ce58f1ba752a783867a594fc7dfbc79f7d1055a1ca86|13016|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/diffusion_pytorch_model.safetensors.index.json|339633cedd3749c029d3c37d59f6d8ab0b9ee28c184933180c91056452f9cef8|90716|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/hyperflow_h3_flash_int8.py|ad4ca921ebdc71d54780e8f36e6a4a0ddbf29e415b037a828141ea955e1cc049|19852|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/hyperflow_h3_flash_transformer.py|e03d07005cacd8d662625678aeadd85746ed301b5354ca92b40d0d7aa9e7d8d8|19169|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/diffusion_pytorch_model-00001-of-00003.safetensors|175790b38e171f1b0027b6b7a5cbb9a946a9e98e9a6e9e0f897da681be9e0fa2|5331906296|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/diffusion_pytorch_model-00002-of-00003.safetensors|47853b57cfc421245d4fa365dafaab474b113c7144a0cef5855849ed4a73d142|5290477648|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/fl2va_int8_convrot/diffusion_pytorch_model-00003-of-00003.safetensors|b5f6516bb503b5ecc64f507037b341de7de42c792904d9f977e3c9c49a11d1c1|5258285344|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|core
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/config.json|9020289c377641f9537e226d5850d1bee4bc4dd3bb6bc8bf7ac87025b24119dc|13542|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/diffusion_pytorch_model.safetensors.index.json|7fb63a7515291c65194ca410aa98f3f8fdc5ca328e2f3488f3e669acc68e90af|94460|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/hyperflow_h3_flash_int8.py|ad4ca921ebdc71d54780e8f36e6a4a0ddbf29e415b037a828141ea955e1cc049|19852|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/hyperflow_h3_flash_transformer.py|e03d07005cacd8d662625678aeadd85746ed301b5354ca92b40d0d7aa9e7d8d8|19169|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/diffusion_pytorch_model-00001-of-00004.safetensors|7630fd9f5d2002a9fac4748190d2b865dfad4b715fc973da974970db8b9ca7a9|5338670032|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/diffusion_pytorch_model-00002-of-00004.safetensors|6f26d16bae5a7f5a05121e0e4360f95cf9a0163c18dc54e79fc42cdb89afc033|5325764328|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/diffusion_pytorch_model-00003-of-00004.safetensors|e24ef706ac68eb76b1269ce0051d2b604ce23e8125d00d8c63ed64a5feb75b3e|5342150184|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/ref2va_int8_convrot/diffusion_pytorch_model-00004-of-00004.safetensors|54b1d4cc02696c749aaa46bdf506675b10c79904019be522179ddd65b2a0f9ba|304661120|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|compare
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/config.json|c2bf235def9d93533087ed8decebe6664bcb26fc98c5a944fd0e5338cb67f968|5350|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json|43e7e17c9c303087297b8bcaf027fa66ca86da94ec91c9ecaa038600a76d8ef4|72345|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model-00001-of-00006.safetensors|2ecbdc09128a86d2764478e1aeea4551bb97b418370cfdc58fd61273d814ba9b|5365163944|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model-00002-of-00006.safetensors|5eab76f555488d4cd0a61f32a3bcfce34c7a777a739a641e97ca52e02f190350|5068974528|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model-00003-of-00006.safetensors|1f7e46fbefdd9fbc6fcbdb54f36c9776d4642220107ffb3c6e3cd387fb0e163e|5341047744|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model-00004-of-00006.safetensors|f3084fd43a292377243e0bf14e606af7ec243935083f98c7cfb8a46bdf3f8495|5344351120|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model-00005-of-00006.safetensors|e94b4b44531fff80440eb728dd5e800961cbea2a82d389b6dc688ac82261658c|5302498352|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/fl2va_bf16/diffusion_pytorch_model-00006-of-00006.safetensors|ead01b7b1c4785caa7cd1bd10d329afa8bab0c6ca0ee3dd8f55d47f7c6f5e7e8|1011854376|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/config.json|2818c97e5f0474e6e60621fa090250df9b2f61a21d7106cb149378328ed68be6|5875|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model.safetensors.index.json|b61cfd573aa37d9a85b973d99be6bedf3f08b2ecd3ee7b9bac70c8553f72dcfc|76088|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model-00001-of-00006.safetensors|9348c719cb1aa0efb243546d9954b87b6fe19b0e43c67054cc89fb665a47fb9f|5317891296|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model-00002-of-00006.safetensors|96b15d3c7ab9f7f7f6762d7fa27cd79265eb257106afbec1bb053d2bcdb42be7|5235274672|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model-00003-of-00006.safetensors|bfb76218b5dc58070dc26fc4a5d4b82842350115fb30cd20e46c0824ea6db6ec|5109836704|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model-00004-of-00006.safetensors|f4251f77eaee84a207df4382ae4b6a7f2156c01abf9e9103125b5664cbd14520|5305819424|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model-00005-of-00006.safetensors|efbb43cc5cc52097b7f4f012a6490845bb1fe902107230af4f3840d82f774458|5341047736|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
MiniMax-H3-HyperFlow-Flash/ref2va_bf16/diffusion_pytorch_model-00006-of-00006.safetensors|98cee8a1b6fe1b22bb0af11f99a047dbce565d5c7f38429a2249809817d588e0|1554596528|VideoRebirthAI/hyperflow-h3-flash|VideoRebirthAI/hyperflow-h3-flash|all
EOF
)

sha_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }

# 该档位要不要这个文件
want_set() {
  case "$SET" in
    core)    [ "$1" = core ] ;;
    compare) [ "$1" = core ] || [ "$1" = compare ] ;;
    all)     true ;;
    *) echo "!! 未知 SET=$SET（可选 core|compare|all）"; exit 2 ;;
  esac
}

# aria2c 优先：-x/-s 16 是对付限速的关键；--auto-file-renaming=false 保证重跑续传同一个文件。
# curl 兜底：--speed-limit/--speed-time 让僵死连接自己断，换下一个源。
download_one() {
  local url="$1" out="$2"
  mkdir -p "$(dirname "$out")"
  if [ "$USE_ARIA2" = 1 ]; then
    aria2c -c -x 16 -s 16 -k 1M --max-tries=5 --retry-wait=5 \
           --connect-timeout=20 --timeout=60 --lowest-speed-limit=10K \
           --auto-file-renaming=false --allow-overwrite=true \
           --console-log-level=warn --summary-interval=30 \
           -d "$(dirname "$out")" -o "$(basename "$out")" "$url"
  else
    curl -fL --retry 5 --retry-delay 5 --retry-connrefused \
         --connect-timeout 20 --speed-limit 10240 --speed-time 120 \
         -C - -o "$out" "$url"
  fi
}

# 远端路径 = 相对DEST路径去掉第一个分量（模型目录）
remote_path() { printf '%s' "${1#*/}"; }

url_for() {  # repo host? remote
  local repo="$1" remote="$2"
  case "$HOST" in
    modelscope) printf 'https://modelscope.cn/models/%s/resolve/master/%s' "$repo" "$remote" ;;
    hf-mirror)  printf 'https://hf-mirror.com/%s/resolve/main/%s' "$repo" "$remote" ;;
  esac
}

if [ "$DOWNLOADER" = auto ]; then
  if command -v aria2c >/dev/null 2>&1; then USE_ARIA2=1; else USE_ARIA2=0; fi
elif [ "$DOWNLOADER" = aria2c ]; then USE_ARIA2=1; else USE_ARIA2=0; fi
echo "  下载器  = $([ "$USE_ARIA2" = 1 ] && echo aria2c || echo curl)"

FAILED=""; DONE=0; SKIP=0; TOTAL_BYTES=0

while IFS='|' read -r rel sha bytes hf_repo ms_repo tier; do
  [ -n "${rel:-}" ] || continue
  want_set "$tier" || continue
  TOTAL_BYTES=$((TOTAL_BYTES + bytes))

  out="$DEST/$rel"
  remote=$(remote_path "$rel")

  if [ -f "$out" ] && [ "$(sha_of "$out")" = "$sha" ]; then
    echo "  [skip] $rel (SHA-256 已对上)"
    SKIP=$((SKIP+1)); continue
  fi

  echo "==== [$(date +%T)] $rel  ($(awk -v b="$bytes" 'BEGIN{printf "%.2f", b/1e9}') GB) ===="
  ok=0
  case "$SOURCE" in
    modelscope) hosts="modelscope" ;;
    hf-mirror)  hosts="hf-mirror" ;;
    *)          hosts="modelscope hf-mirror" ;;
  esac
  for HOST in $hosts; do
    if [ "$HOST" = modelscope ]; then repo="$ms_repo"; else repo="$hf_repo"; fi
    url=$(url_for "$repo" "$remote")
    echo "  -> [$HOST] $url"
    download_one "$url" "$out" && [ "$(sha_of "$out")" = "$sha" ] && { ok=1; break; }
    echo "  !! [$HOST] 失败或 SHA-256 不符，换下一个源"
  done

  if [ "$ok" = 1 ]; then
    DONE=$((DONE+1)); echo "  ✓ SHA-256 OK"
  else
    echo "  ✗ $rel 下载失败"
    FAILED="$FAILED $rel"
  fi
done <<< "$MANIFEST"

# ---------------------------------------------------------------------------
# 校验一：HyperFlow LoRA 的结构契约
# 融合缩放 = alpha/rank，**每份权重都不一样**（Turbo 那边有过同目录同任务同分辨率
# 只差一个小版本号、缩放差 16 倍的先例，用错能正常加载只出垃圾）。这份是 rank 256 /
# alpha 256 -> 1.0，但仍然逐份从 header 读，不写死。
# ---------------------------------------------------------------------------
LORA_FILE="$DEST/$LORA_DIR/minimax_h3_hyperflow_8step_v1.0.safetensors"
if [ -f "$LORA_FILE" ]; then
  echo
  echo "==== [$(date +%T)] 校验 HyperFlow LoRA 结构 ===="
  python3 - "$LORA_FILE" <<'PY' || FAILED="$FAILED struct:lora"
import json, re, struct, sys

path = sys.argv[1]
with open(path, "rb") as fh:
    header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
keys = [k for k in header if k != "__metadata__"]
meta = header.get("__metadata__") or {}

blocks  = {int(m.group(1)) for k in keys if (m := re.search(r"transformer_blocks\.(\d+)\.", k))}
refiner = {int(m.group(1)) for k in keys if (m := re.search(r"refiner_blocks\.(\d+)\.", k))}
modules = {k.split(".lora_")[0] for k in keys}

ranks = {header[k]["shape"][0] for k in keys if ".lora_A" in k}
rank  = next(iter(ranks)) if len(ranks) == 1 else None
alpha = meta.get("lora_alpha") or meta.get("alpha")
scale = f"{float(alpha)/rank:g}" if (alpha and rank) else "未知"

def meta_list(value):
    """safetensors 的 metadata 只能是字符串，列表是以 JSON 文本存的。

    直接 isinstance(value, list) 会永远为假 —— 这个坑踩过一次：sigmas 明明是 9 个
    点，却被判成 None 让整个校验失败。字符串里也允许用逗号分隔。
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    text = str(value).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [p.strip() for p in text.strip("[]").split(",") if p.strip()]
    return parsed if isinstance(parsed, list) else None

sigmas = meta_list(meta.get("hyperflow_sigmas"))
nfe    = (len(sigmas) - 1) if sigmas else None

print(f"  tensors={len(keys)}  modules={len(modules)}  blocks={len(blocks)}/50  refiner={len(refiner)}/2")
print(f"  rank={rank}  alpha={alpha}  融合缩放={scale}")
print(f"  sigmas={sigmas}")
print(f"  NFE={nfe}  gate={meta.get('hyperflow_gate')}  "
      f"shift(v/a)={meta.get('hyperflow_video_shift')}/{meta.get('hyperflow_audio_shift')}")
print(f"  base_model={meta.get('base_model')} @ {meta.get('base_model_revision')}")
print(f"  tasks={meta_list(meta.get('tasks'))}  subfolders={meta_list(meta.get('compatible_subfolders'))}")

problems = []
if len(modules) != 316: problems.append(f"模块数应为 316，实为 {len(modules)}")
if len(blocks) != 50:   problems.append(f"transformer_blocks 覆盖 {len(blocks)}/50")
if len(refiner) != 2:   problems.append(f"refiner_blocks 覆盖 {len(refiner)}/2")
if rank != 256:         problems.append(f"rank 应为 256，实为 {rank}")
if nfe != 8:            problems.append(f"应为 8 NFE，实为 {nfe}")
if not any("endpoint_time_embedder" in k for k in keys):
    problems.append("缺少 endpoint_time_embedder —— 不是 HyperFlow 那份")
if problems:
    print("  !! " + "；".join(problems)); sys.exit(1)
print("  ✓ 结构契约通过（316 模块 / 50 块 / 2 refiner / rank 256 / 8 NFE / endpoint 嵌入器在位）")
PY
fi

# ---------------------------------------------------------------------------
# 校验二：Flash 每个 subfolder 的 config 与 index 自洽
# 这一步顺便把改造范围直接打出来（丢哪些块、多少层低秩、量化方案），
# 免得后面还要再读一遍 config。
# ---------------------------------------------------------------------------
for sub in fl2va_int8_convrot ref2va_int8_convrot fl2va_bf16 ref2va_bf16; do
  d="$DEST/$FLASH_DIR/$sub"
  [ -f "$d/config.json" ] || continue
  echo
  echo "==== [$(date +%T)] 校验 Flash/$sub ===="
  python3 - "$d" <<'PY' || FAILED="$FAILED struct:$sub"
import glob, json, os, sys

d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
idx = glob.glob(os.path.join(d, "*.index.json"))
wm = json.load(open(idx[0]))["weight_map"] if idx else {}
q = cfg.get("quantization") or {}
lr = cfg.get("lowrank_ranks") or {}
shards = sorted({v for v in wm.values()})

print(f"  class={cfg.get('_class_name')}  num_layers={cfg.get('num_layers')}  "
      f"dropped_blocks={cfg.get('dropped_blocks')}")
print(f"  lowrank_ranks={len(lr)} 层（rank {min(lr.values())}–{max(lr.values())}）" if lr else "  lowrank_ranks=无")
print(f"  time_embed_dim={cfg.get('time_embed_dim')}  hyperflow_gate={cfg.get('hyperflow_gate')}")
print(f"  quantization={q.get('method')} group={q.get('group')} linears={len(q.get('linears') or [])}")
print(f"  index: {len(wm)} tensors / {len(shards)} shard")
missing = [s for s in shards if not os.path.exists(os.path.join(d, s))]
if missing:
    print(f"  !! 缺 shard: {missing}"); sys.exit(1)
if not wm:
    print("  !! 没有 index.json"); sys.exit(1)
print("  ✓ shard 齐全，index 自洽")
PY
done

echo
echo "---- 目录内容 ----"
for d in "$DEST/$LORA_DIR" "$DEST/$FLASH_DIR"; do
  [ -d "$d" ] && { du -sh --apparent-size "$d"; find "$d" -maxdepth 2 -mindepth 1 -type d | sed 's/^/    /'; }
done

if [ -n "$FAILED" ]; then
  echo
  echo "!! 下载或校验失败:$FAILED"
  echo "   请重跑本脚本，已完成的文件会复用。"
  exit 1
fi

echo
echo "==== 全部成功（新下 $DONE 个，跳过 $SKIP 个，清单合计 $(awk -v b="$TOTAL_BYTES" 'BEGIN{printf "%.2f", b/1e9}') GB）===="
echo
cat <<'NEXT'
下一步（本脚本不做）：

底座：**不需要下载**。2026-11-30 已核实——
  - 我们的 /nfs-models/wuhanjisuan894/models/MiniMax-H3/transformer 第 1 个 shard 的
    sha256 = 2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028，
    与 HF 上 42ed227e（我们 8 月下载的快照）和 83db0c0e（HyperFlow header 声明的那一版）
    **逐字节相同**；两版的 14 个 shard 尺寸与 LFS oid 全部一致。
  - 结论：底座没有漂移，LoRA 增量可以直接烘，不必重拉 124 GB。
  - 该目录是 diffusers 布局（transformer/ + transformer_ref/ 各 62 GB、638 tensors、
    transformer_blocks.N.attn.to_q + time_embedder.linear_1/.linear_2 命名），
    正好等于 HyperFlow header 里 compatible_subfolders=["transformer","transformer_ref"]。
  - 共享组件（Qwen3-VL-32B 文本编码器 63 GB / video_vae 9.8 GB / audio_vae 578 MB /
    tokenizer / processor）也都在
    /nfs-models/wuhanjisuan894/models/MiniMax-H3/FL2VA/ 下，Flash 同样直接指过去。

A) hyperflow LoRA —— 316 个模块里 312 个（50 blocks×6 + 2 refiner×6）加上
   time_embedder.linear_1/linear_2 在这份 diffusers 底座上 1:1 命中；
   **只有 endpoint_time_embedder.linear_1/2 这 4 个张量没有落点**，因为底座里没有
   这个模块。所以：
   1. 不能只靠离线烘焙落地，必须先在引擎里加 dual-time (t, r) 条件注入
      （vllm_omni/diffusion/models/minimax_h3/ 下目前 0 处 endpoint/two-time 引用）。
   2. 现有两个 LoRA loader 都拒收这份：lora.py 固定 rank 128 + 靶集合 50×6+2×6，
      npu/lora.py 固定 rank 64 + 只认一个文件名 + t2va only。
   3. 钥匙名 transformer_blocks./attn.to_out.0/ff.net.0.proj/.ff.net.2 这一段
      turbo 的 _TURBO_WEIGHTS_MAPPER 已经能吃，可以直接复用。
   4. ⚠️ 动态 LoRA 在 DiT 处于 model-level CPU offload / layerwise offload 时被显式
      拒绝（pipeline_minimax_h3.py:1494-1516），而现网 fl2va/ref2va 档是
      enable_cpu_offload: true。上运行时挂载要先改 offload 策略。

B) hyperflow-h3-flash —— 这不是 LoRA，是换一个模型，需要新 transformer 实现：
   dropped_blocks=[6,21,22]（47 块）、102 层逐层不同 rank 的低秩 down/up、
   180 层 INT8 convrot、time_embed_dim=16 的 endpoint embedder。
   ⚠️ 别指望"把低秩乘回稠密权重"绕过：乘回去约 29B 参数、INT8 后约 29 GB，
      单卡 40G 就悬了，Flash 的体积优势基本被吃掉；而且 dropped_blocks /
      endpoint embedder / dual-time 这三样照样绕不过。

C) A/B 素材本地已齐，不用再下：MiniMax-H3-Turbo-LoRA/、DMAD-H3-8step-FL2VA-BF16-vLLM、
   MiniMax-H3-FL2VA-LarryV4-600EMA-BF16-{6,8}step-vLLM、PikaFlex-SingV13P/SingV2P、
   FastVideo-FastH3-4step、MiniMax-H3-pruned-r16 / Pruned-r8，以及 INT8/W8A16/W4A16/NF4。
   据此可以对 8 步 hyperflow 与现网 Pika 6 步、Turbo4、Larry6、DMAD8 做同 seed 对比。

D) 许可证：两份权重都是 MiniMax-H3 衍生作品，走 MiniMax H3 社区许可——
   欧盟/英国/韩国/美国不在授权地域内；年收入 >2000 万美元需书面授权；产品 UI 须显示
   "MiniMax H3"；公开发布的生成内容须标注 AI 生成；输出不得用于训练其他模型。
   LICENSE/NOTICE 必须随权重一起保留（再分发条款）。
NEXT
