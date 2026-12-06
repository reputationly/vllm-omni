#!/usr/bin/env bash
# MAGI-2 Preview, SP8 across two nodes (4 GPUs each) driven by Ray.
set -u
LOG=/root/magi2_sp8_$(date +%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1
echo "==== [$(date +%T)] SP8 launch"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
python3 - <<'PY'
import ray
ray.init(address="auto")
print("ray resources:", ray.cluster_resources())
PY
exec python3 /root/run_magi2_wrap.py \
  --model /root/magi2-local \
  --model-class-name Magi2Pipeline \
  --prompt "A red fox walks through fresh snow while wind moves the pine branches." \
  --height 256 --width 448 --num-frames 125 --fps 12.5 \
  --num-inference-steps "${STEPS:-1}" \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --enforce-eager \

  --extra-body '{"seconds":10,"resolution":"272p"}' \
  --output /root/magi2_smoke/magi2_272p_sp8.mp4
