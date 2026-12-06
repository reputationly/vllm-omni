#!/usr/bin/env bash
# MAGI-2-preview 在 4×A100-PCIE-40G 上的 272p 单步冒烟（DLO SP4 rank-local）。
#
# 目的只有一个：拿到三个数
#   1) 能不能起来（拓扑校验 / 权重加载 / mmap 规划）
#   2) 每卡峰值 HBM
#   3) 单步耗时 + host 内存峰值
# 不是质量评估。1 步的输出必然是噪声。
set -u
set -o pipefail
IMG="${IMG:-crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-latest}"
CKPT="${CKPT:-$([ -d /root/magi2-local/preview ] && echo /root/magi2-local || echo /nfs-models/wuhanjisuan894/models/MAGI-2-preview)}"  # 容器内可见路径
OUT="${OUT:-/root/magi2_smoke}"
STEPS="${STEPS:-1}"
LOG="${LOG:-/root/magi2_smoke_$(date +%m%d_%H%M).log}"
mkdir -p "$OUT"

echo "==== [$(date +%F' '%T)] MAGI-2 smoke: STEPS=$STEPS" | tee "$LOG"
echo "     image = $IMG" | tee -a "$LOG"
echo "     ckpt  = $CKPT" | tee -a "$LOG"

echo "--- GPU 初始状态" | tee -a "$LOG"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a "$LOG"
echo "--- host 内存" | tee -a "$LOG"
free -g | tee -a "$LOG"

# 采样：host 可用内存 + 每卡显存，每 20s 一次
( while true; do
    printf '%s host_avail=%sGiB gpu=%s\n' "$(date +%T)" \
      "$(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo)" \
      "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ',' )" >> "$OUT/.sample.log"
    sleep 20
  done ) & MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

START=$(date +%s)
docker rm -f magi2smoke >/dev/null 2>&1 || true
docker run --rm --name magi2smoke --gpus all --shm-size=16g \
  -v /nfs-models:/nfs-models:ro \
  -v /root/magi2-local:/root/magi2-local:ro \
  -v /root/run_magi2_wrap.py:/root/run_magi2_wrap.py:ro \
  -v /root/magi2-embeds.pt:/root/magi2-embeds.pt:ro \
  -v /root/magi2-patch/pipeline_magi2.py:/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/magi2/pipeline_magi2.py:ro \
  -v /root/magi2-patch/conditioning.py:/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/magi2/conditioning.py:ro \
  -v /root/magi2-patch/mh_moe_cuda.py:/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/magi2/layers/cuda/mh_moe.py:ro \
  -w /app/vllm-omni \
  -v "$OUT":/out \
  -e MAGI2_FLASH_ATTN_VERSION="${MAGI2_FLASH_ATTN_VERSION:-2}" \
  -e MAGI2_TEXT_ENC_OFFLOAD_MODE="${MAGI2_TEXT_ENC_OFFLOAD_MODE:-split}" \
  -e MAGI2_PROMPT_EMBEDS="${MAGI2_PROMPT_EMBEDS:-/root/magi2-embeds.pt}" \
  -e VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT_S="${VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT_S:-7200}" \
  -e VLLM_OMNI_DLO_DP_WAVE_TIMEOUT="${VLLM_OMNI_DLO_DP_WAVE_TIMEOUT:-7200}" \
  -e MAGI2_MOE_TOKEN_CHUNK="${MAGI2_MOE_TOKEN_CHUNK:-2048}" \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
  -e MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e HF_HUB_OFFLINE=1 \
  "$IMG" \
  python3 /root/run_magi2_wrap.py \
    --model "$CKPT" \
    --model-class-name Magi2Pipeline \
    --prompt "A red fox walks through fresh snow while wind moves the pine branches." \
    --height 256 --width 448 --num-frames 125 --fps 12.5 \
    --num-inference-steps "$STEPS" \
    --tensor-parallel-size 1 --ulysses-degree 4 \
    ${ENFORCE_EAGER:+--enforce-eager} \
    ${PROFILE:+--enable-diffusion-pipeline-profiler} \
    --enable-distributed-layerwise-offload --dlo-no-use-allgather \
    --extra-body '{"seconds":10,"resolution":"272p"}' \
    --output /out/magi2_272p_smoke.mp4 2>&1 | tee -a "$LOG"
RC=$?
END=$(date +%s)

kill $MON 2>/dev/null || true
echo "==== [$(date +%T)] exit=$RC 总耗时 $((END-START))s" | tee -a "$LOG"
echo "--- 峰值采样（host_avail 最小值 / 每卡最大显存）" | tee -a "$LOG"
awk '{
  for (i=1;i<=NF;i++) {
    if ($i ~ /^host_avail=/) { gsub(/[^0-9]/,"",$i); if (minh=="" || $i<minh) minh=$i }
    if ($i ~ /^gpu=/) { n=split(substr($i,5), a, ","); for (j=1;j<=n;j++) if (a[j]!="" && a[j]+0>gmax[j]) gmax[j]=a[j]+0 }
  }
} END {
  printf "  host 最低可用: %s GiB\n", minh
  for (j=1;j<=4;j++) printf "  GPU%d 峰值: %.1f GiB\n", j-1, gmax[j]/1024
}' "$OUT/.sample.log" 2>/dev/null | tee -a "$LOG"
ls -la "$OUT" | tee -a "$LOG"
exit $RC
