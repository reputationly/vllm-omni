# Singularity v2 社区三份文件能否直接用 — 2026-10-27

回答两个问题：**引擎能不能直接吃这三份文件**，以及**为什么还要自己烘焙**。

## 一、三份文件是什么

| 文件 | 大小 | 布局 | 张量 |
| --- | --- | --- | --- |
| `..._v2_bf16.safetensors` | 61.73 GiB | ComfyUI 单文件，**无** `comfy_quant` | 535 |
| `..._v2_int8.safetensors` | 31.67 GiB | ComfyUI 单文件，逐层 `comfy_quant`，组 256×200 + 64×50 | 1035 |
| `..._v2_pruned_int8.safetensors` | 19.53 GiB | 同上，但**已剪枝**：`adaln_t_table` [1025,8] + 51 个 AdaLN [96768,8] | 932 |

三份都是 ComfyUI 单文件（`model.diffusion_model.` 前缀），不是 diffusers 分区；引擎读不了，必须先转换一次。转换是机械的：

- **bf16**：去前缀、QKV 按头重排（`[q,k,v]` → `[head][q,k,v]`）、`adaln_proj.linear.bias` → `folded_bias`、**不需要** SwiGLU 换半区。工具：`tools/minimax_h3/convert_comfy_bf16_to_partition.py`（本次新增）。
- **int8**：去 ConvRot（逐层读组大小）、反量化、同上重排。工具：`convert_comfy_convrot_to_partition.py`。
- **int8 + pruned**：同 int8，另外 `adaln_t_table` → `time_embedder.table`。注意 `--reference` 的曲线表必须和源文件一致：作者用他们自己的秩 8 基，和我们的基差 1.98，直接借用会拒绝。做法是建一个只含**源文件自身 table + 零 basis/mean** 的参考（basis/mean 推理不读，仅 provenance/LoRA 投影用）。

产物：

```
MiniMax-H3-Singularity-v2-bf16-partition          535 张量 / 15 分片 / 61.7 GiB
MiniMax-H3-Singularity-v2-community-pruned-partition  534 张量 / 10 分片 / 37.5 GiB
```

bf16 分区对 int8 反量化分区逐张量核对：`qkv 1.3e-2 / fc1 1.4e-2 / out_proj 1.8e-2`，正是逐 tensor int8 量化噪声的量级（错排时是 1.45，即 145%）。

## 二、为什么原来还要"烘焙"

只有一个原因：**VDN**。8 步 turbo 是低秩增量，要投影到该 checkpoint 自己的曲线上（`adaln_t_table` 的基），再融进权重或运行时加载。社区文件不带 VDN。

这次证明**不必写进权重**：把 turbo 投到作者的曲线上（重构 2.111e-05、51 个模块、delta 误差 max 2.3e-05），直接以 `--lora-path` 运行时融合即可，省掉 37.5 GiB 的 bake。

## 三、出片对比（同一浪人 ref2va 请求、seed 2200、5 s）

| 配置 | t=0 亮度/锐度 | t=4.2 | 运动 | 画面 |
| --- | --- | --- | --- | --- |
| **社区 pruned @ 50 步，无加速** | 27.4 / 2.03 | 36.6 / 2.42 | 30.5 | 干净 |
| **社区 pruned + VDN 8 步** | 21.7 / 1.83 | 33.4 / 1.94 | 32.9 | 干净 |
| 我们自己剪的 v2（修复版）+ VDN 8 步 | 23.0 / 1.87 | 33.0 / 2.02 | 33.3 | 干净 |
| 官方 Ref2VA（未剪枝）+ VDN 8 步 | 45.5 / 2.66 | 87.0 / 2.72 | 75.3 | 干净 |
| v1.3 + VDN 8 步 | 58.8 / 1.45 | 82.9 / 2.37 | 71.3 | 干净 |

## 四、结论

1. **三份文件都能用**，但都要过一次格式转换；bf16 那份需要新增的 no-quant 转码路径（本次已补，含 qkv 重排与 naming 修正）。
2. **不需要自己剪枝**：作者的 pruned 版直接可转、可跑。
3. **不需要把 turbo 烘进权重**：投影到其自身曲线后运行时加载即可（本项目首次验证这条路径在 pruned 底座上成立）。
4. **我们自己剪的 v2 与作者剪的 v2 出片等价**（21.7/33.4 对 23.0/33.0，运动 32.9 对 33.3），说明剪枝工具是对的；之前那批崩坏是偏置 bug，已修。
5. **v2 偏暗是权重本身的性质**，不是剪枝、不是 VDN、也不是量化：
   - 50 步无加速时仍只有 27.4→36.6（官方同级 45.5→87.0）；
   - 两条剪枝路径在 8 步 VDN 下几乎重合。
   上线要接受这个观感，或者换 v1.3 / 官方 Ref2VA。

## 五、复现命令

```bash
# bf16 -> partition
python3 tools/minimax_h3/convert_comfy_bf16_to_partition.py \
  --src /nfs-data/models/MiniMax-H3-Singularity-v2/Minimax-h3_Singularity_ref2va_v2_bf16.safetensors \
  --reference /nfs-data/models/MiniMax-H3-Singularity-v2-partition \
  --dst /nfs-data/models/MiniMax-H3-Singularity-v2-bf16-partition \
  --check /nfs-data/models/MiniMax-H3-Singularity-v2-partition

# pruned -> partition（先建含源 table + 零 basis/mean 的参考）
python3 tools/minimax_h3/convert_comfy_convrot_to_partition.py \
  --src .../_v2_pruned_int8.safetensors \
  --reference /nfs-data/models/_ref-community-v2-pruned \
  --dst /nfs-data/models/MiniMax-H3-Singularity-v2-community-pruned-partition

# turbo 投影到社区曲线（不烘焙）
python3 tools/minimax_h3/project_vdn_turbo_to_pruned_curve.py \
  --vdn /nfs-data/models/VDN-MiniMax-H3/stage-dmd-step-250 \
  --pruned /nfs-data/models/MiniMax-H3-Singularity-v2-community-pruned-partition \
  --full /nfs-data/models/MiniMax-H3-Singularity-v2-partition \
  --dst /nfs-data/models/VDN-MiniMax-H3/stage-dmd-step-250-curve-community
```

服务时：`--lora-path stage-dmd-step-250-curve-community` + `diffusion_attention_backend: VDN_WINDOW_ATTN` + 8 步。

> 注意：50 步需要 `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT` 默认 600 s 不够，会报 `DLO DP collective wave timed out`，调到 3600 才能跑完。
