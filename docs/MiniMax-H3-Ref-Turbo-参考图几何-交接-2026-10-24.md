# MiniMax-H3 Ref Turbo 参考图几何与显存包络 — 交接文档 — 2026-10-24

> 面向执行者。读完应该能：正确起一个 Ref Turbo 实例、知道为什么必须这么起、
> 知道契约上限下显存落在哪、以及为什么**不能**顺手去改引擎默认值。
>
> 前置文档：`docs/MiniMax-H3-Turbo-LoRA-接入手册.md`（下权重、烘焙、组装）、
> `deploy-configs/minimax_h3_ref2va_bf16_a100_40g.yaml`（正式 Ref2VA 配置）、
> `deploy-configs/minimax_h3_ref2va_w8a8_a100_40g.yaml`（INT8 形态）。

---

## 0. 一句话

**Ref Turbo 实例必须让参考图走 `match` 几何。** 否则参考图会被 HTTP 入口拉伸到画布比例，
出片出现红/橙斑块状肤色伪影、五官发糊。引擎默认（`legacy` contract）不满足这条，
正式配置（`fixed_area`）满足——差别就是这一档 setting。

上游原话（`ModelTC/Minimax-H3-Turbo` README）：

> In our distillation training, we use `match`, so the reference-image pixel budget
> follows the target training resolution. For our distilled models, **we recommend
> selecting `match`**.

---

## 1. 部署硬约束

Ref Turbo（`minimax_h3_ref2v_turbo_*` 烘出来的 partition）**二选一**，都等价：

| 方式 | 做法 | 说明 |
| --- | --- | --- |
| 用正式配置 | `--deploy-config deploy-configs/minimax_h3_ref2va_bf16_a100_40g.yaml` | 该文件的 `env:` 已设 `VLLM_OMNI_H3_INFERENCE_CONTRACT=legacy` + `VLLM_OMNI_H3_REF_IMAGE_GEOMETRY=fixed_area` + `MAX_PIXELS=1032192`；pipeline 见到分区里的 `distilled` 会自动换成 `match` |
| 显式指定 | `VLLM_OMNI_H3_REF_IMAGE_GEOMETRY=match` | 绕开 `fixed_area` 那一跳，直接给最终值；服务层与 pipeline 看到的一致 |

**不要用裸默认起**（只给 `--model` + 资源参数）。那样 contract 落 `legacy`、
几何落 `legacy_canvas_prestretch`，参考图被拉伸——2026-10-24 的实测就是这么踩的。

验收看两条：

- 出片脸部干净、无红橙斑块；
- 参考图长宽比与画布不同时，画面**不**被压扁（`legacy` 会被压扁）。

另外七个 `VLLM_OMNI_*` 环境变量必须配全（含默认 600 s 的 `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT`），
清单与踩坑记录见 §3.1。

---

## 2. 证据（2026-10-24，4×A100-40G，768p / 5.17 s / 4 NFE）

四个臂各起一台，同一套生产参数（`tp4` + offload + tiling + `FLASH_ATTN` + compile regional）：

| 臂 | 用例 | 墙钟 (s) | 峰值显存 |
| --- | --- | --- | --- |
| fl2v v1.3（新） | neutral / conflict | 135.1 / 92.2 | 24.8 GB |
| fl2v v1.2 | neutral / conflict | 141.5 / 76.5 | 24.8 GB |
| ref2v v1.0-768p（新） | s42 / s43 | 194.0 / 132.8 | 26.4 GB |
| ref2v v0.1-544p | s42 / s43 | 241.3 / 140.3 | 26.4 GB |

> 首例含冷启动（autotune/compile），**不能**拿来比速度；同 prompt 同 seed 只有一例，
> 差异都在噪声量级。这组数字只说明“四臂都能在 4×40G 上跑通”。

几何对照（同 partition、同请求，只换 `VLLM_OMNI_H3_REF_IMAGE_GEOMETRY`）：

| 图 | 内容 |
| --- | --- |
| `/nfs-output/h3_turbo_eval/cmp_r10_legacy_vs_match.png` | 新 LoRA：上=`legacy`（红脸）、下=`match`（干净） |
| `/nfs-output/h3_turbo_eval/cmp_r01_legacy_vs_match.png` | 旧基线 v0.1：上=`legacy`、下=`match`（构图变宽，画质不退化） |

结论：**红脸是几何造成的，不是权重**。开 `match` 后新 LoRA 至少与 v0.1 同级。

其余产物在 `/nfs-output/h3_turbo_eval/results/`
（`v13_*` / `v12b_*` / `r10_*newref` / `r01_*newref` / `r10m_match_s42` / `r01m_match_s42`），
每个目录含 `output.mp4`、`summary.json`、逐 2 秒显存采样。

---

## 3. 显存包络（ref2v 4step v1.0_768p，4×A100-40G，1344×768）

契约上限由代码定死：总参考数 **≤12**（`MINIMAX_H3_MAX_REFERENCE_COUNT`）、参考视频
总时长 **≤15 s**、输出时长 legacy 契约 **2–16 s**。

| 负载 | 形态 | 墙钟 | 峰值 GPU | 峰值主机 |
| --- | --- | --- | --- | --- |
| 5 s / 1 图 | BF16 | 112.2 s | 24.8 GB | — |
| 5 s / 9 图 | BF16 | 94.2 s | 24.4 GB | — |
| 15 s / 1 图 | BF16 | 251.3 s | 26.8 GB | — |
| 15 s / 9 图 | BF16 | 289.6 s | 26.5 GB | — |
| 15 s / 8 图 + **1 视频** + 1 音频 | BF16 | 483.7 s | 30.1 GB | 188.3 GiB |
| 15 s / 8 图 + **2 视频** + 1 音频 | BF16 | 698.3 s | 33.8 GB | 191.0 GiB |
| **15 s + 12 参考（8 图 + 3 视频 + 1 音频）** | BF16 | 901.8 s | **36.5 GB** | 189.4 GiB |
| 同上（契约上限） | **INT8 W8A8** | **770.3 s** | **33.5 GB** | 171.0 GiB |

三条结论：

1. **吃显存的不是图片数量，是参考视频。** 1→9 张图几乎不动（24.8 vs 24.4 GB）；
   每加一条参考视频约 **+200 s / +3 GB**。
2. **BF16 能跑满契约上限，但只剩 3.5 GB 余量**（36.5/40）；任何上浮都会顶穿。
3. **INT8 W8A8 快 15%、省 3 GB 显存、省 18 GB 主机内存**，同 seed 出片肉眼无差
   （亮度 126.9 vs 126.5、对比度 49.0 vs 48.6）。

产物路径：

```text
/nfs-models/wuhanjisuan894/models/MiniMax-H3-Ref2VA-Turbo4-768p-v1.0-BF16-vLLM   62 GB
/nfs-models/wuhanjisuan894/models/MiniMax-H3-Ref2VA-Turbo4-768p-v1.0-INT8        44 GB
```

INT8 用 `activation_scheme: dynamic`（W8A8），按 `minimax_h3_ref2va_w8a8_a100_40g.yaml` 起；
**不要传 `--quantization`**，否则会走在线量化把已序列化的 INT8 权重再量化一遍。

### 3.1 七个 `VLLM_OMNI_*` 一个都不能少（尤其第四个）

```text
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT_S=7200
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=0
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200      ← 默认 600 s，漏了必踩
VLLM_OMNI_H3_OFFLOAD_DIT_BEFORE_VAE=1
VLLM_OMNI_H3_VAE_REVERT_FRAME_CHUNK=8
VLLM_OMNI_H3_REF_IMAGE_GEOMETRY=match    ← 或用正式 yaml 的 fixed_area
```

`VLLM_OMNI_DLO_DP_WAVE_TIMEOUT` 默认 **600 s**（`multiproc_executor.py:48`）。漏配时，
任何总时长超过 ~10 分钟的请求都会在 **631 s 左右**被杀，而报错信息是
`Stage-0 inline diffusion engine is dead`——看起来极像 OOM，实际是超时。
本文档 2026-10-24 的两次“失败”就是栽在这上面，排查时先看墙钟是不是 ~631 s。

---

## 4. 代码路径：谁决定、谁执行

| 环节 | 位置 | 事实 |
| --- | --- | --- |
| 真正拉伸的地方 | `vllm_omni/entrypoints/openai/serving_video.py:482-505` | 命中就在 HTTP 入口把图 `resize` 成画布，注释自己写着“distorted here” |
| 是否拉伸的判据 | `vllm_omni/diffusion/model_metadata.py:227-295` | `reference_images_bind_output_canvas()` → `_minimax_h3_strategy(od_config)` → `resolve_strategy(...)`；**看不到**分区的 `distilled` |
| 自动切 `match` | `vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py:1077-1098` | 条件：`partition == ref2va` 且当前模式是 **`fixed_area`** 且 `release["distilled"]` 存在 |
| 默认几何 | `vllm_omni/diffusion/models/minimax_h3/strategy.py:305-324` | `legacy_strategy()` 固定 `reference_image_geometry_mode="legacy_canvas_prestretch"`，docstring 写“改任何一个值都是回归” |
| 准入比例范围 | 同上 `:322`（legacy `0.4, 2.5`）与 `:346`（official `0.25, 4.0`） | 两层不一致，`match` 之后 pipeline 才会看到真实比例 |
| 面积上限 | `pipeline_minimax_h3.py:1115` | `max_pixels` **所有模式**都生效（`fixed_area_pixels` 才是 `fixed_area` 专属）；所以 `MAX_PIXELS=1032192` 在 `prestretch` 下依然防 9 图 OOM |

因为拉伸发生在服务层、而服务层拿不到 `distilled`，所以：

> **自动切 `match` 只在 `fixed_area` 起点上有效。**
> `legacy` 起点（引擎默认）永远不会被升级，参考图一直被拉伸。

---

## 5. 现网现状（2026-10-24 核对）

现网 ref2va 实例（`gpu33` / `minimax-h3-ref2va-4tj89-run-0`）容器 env：

```text
VLLM_OMNI_H3_REF_IMAGE_MAX_PIXELS=1032192
（没有 VLLM_OMNI_H3_REF_IMAGE_GEOMETRY）
```

`deploy-configs/minimax_h3_singularity_vdn8_ref2va_a100_40g.yaml` 也没有几何字段
（其注释明确说 `VLLM_OMNI_*` 挪不进 YAML，在 GPUStack 环境里配）。按解析顺序：
contract 未设 → `legacy`，几何未设 → `legacy_canvas_prestretch`。

**即现网 ref2va 跑的是拉伸几何。** 但这条要分开看：

- 对 **Ref Turbo**：与上游蒸馏训练不一致，必须按 §1 修正；
- 对**现网 VDN**：它的训练几何不一定等同于 light2vx 那套，拉伸可能是当年调过的。
  **不能**据此断定现网有缺陷，要用同 prompt/同 seed 的 `prestretch` vs `match` A/B 才能下结论。

---

## 6. 三个“不要”（都已按代码核过）

1. **不要只改 `pipeline` 里那行 `fixed_area` 条件。**
   服务层会先把图拉伸掉，pipeline 再 `match` 也只是保持“已被拉伸过的比例”，结果不变；
   而且两层准入比例不同（`0.4–2.5` vs `0.25–4.0`）。
2. **不要给装配工具加几何字段写进 `model_index.json`。**
   引擎没有任何地方读它（全仓只有 `reference_image_geometry.py` 自己被引用）。
   现有自动切换信号就是 `distilled`，我们的 partition 已经带了，不需要 schema 改动。
3. **不要直接改 `legacy_strategy()` 的默认值。**
   现网 VDN ref2va 正吃这套行为，`strategy.py` 的 docstring 明确“改任何值都是回归”；
   真要动，先做 §4 的 A/B。

---

## 7. 若要把默认改安全（方案骨架，未实施）

目标：让“默认”对 Ref Turbo 也是对的，同时不动 VDN 现网。

1. **抽共享解析器**：让 `model_metadata.reference_images_bind_output_canvas()` 与
   pipeline 调同一个函数，输入同时包含 strategy **与** release（`distilled` 标记）。
2. **把标记送到服务层**：服务层目前只有 `od_config`。可行路径是启动时把分区是否
   `distilled` 记进 config——已有先例：`minimax_h3_inference_contract` 就是
   `omni_config.py:840` → `stage_config.py:494` → `omni_engine_base.py:376` 这么传的。
3. **区分“未指定”与“显式指定”**：只有当几何**未被显式设置**时才自动升级，
   否则运维显式选的 `legacy_canvas_prestretch` 会被覆盖。

前置条件：现网 VDN 的 `prestretch` vs `match` A/B 结果。达不到就不动默认，
只保留 §1 的部署约束。

---

## 8. 尚未验证

- **shift 6/3 是推断**：上游规格表只到 FL2VA v0.1 / v1.0 / v1.0 768p 和 Ref2VA 4-step v0.1，
  `v1.1–v1.3` 与 Ref2VA 768p 都没进表。我们按 `_768p` 邻居取 6.0/3.0，组 partition 前
  已实测出片正常，但**不是官方规格**。
- **上游 ref2va 用例是多图 + 结构化 prompt**（`subject_definitions` / `summary` /
  `retention_analysis` / `detailed_description` / `overall_soundscape` / `non_diegetic_music`，
  一次 1–3 张参考图）。本次只测了单图 + 简单 prompt，多图路径未验。
- **fl2v v1.3 vs v1.2**：画质同级，速度差在噪声内，未做 3 prompt × 2 seed 的完整 A/B。
- **1080p 与超过 16 s**：契约外，未测；BF16 在契约上限已只剩 3.5 GB 余量，
  这两档基本只能走 INT8，但没有数据。
- **INT8 对 4 步蒸馏的画质**：只在一条 15 s 满参考的请求上目视对比过（无差别），
  没有做多 prompt / 多 seed 的量化画质评测。
- **`VLLM_OMNI_H3_REF_VIDEO_NO_UPSCALE=1`**：零成本的参考视频显存旋钮，
  在“参考视频小于画布”时才有意义；本次素材已是 1344×768，未测。
- **音频质量**：所有用例只校验了 aac/32 kHz/2ch 容器属性，内容未做 A/B。

---

## 9. 复现命令

```bash
M=/nfs-models/wuhanjisuan894/models
# 起一个 Ref Turbo 臂（等价于正式配置）
docker run -d --name h3cmp-r10 --gpus all --ipc=host --network host --shm-size 64g \
  -v /nfs-models:/nfs-models -v /nfs-output:/nfs-output \
  -e VLLM_OMNI_H3_OFFLOAD_DIT_BEFORE_VAE=1 -e VLLM_OMNI_H3_VAE_REVERT_FRAME_CHUNK=8 \
  -e VLLM_OMNI_H3_REF_IMAGE_GEOMETRY=match \
  "$IMG" vllm serve $M/MiniMax-H3-Ref2VA-Turbo4-768p-v1.0-BF16-vLLM --omni \
  --num-gpus 4 -tp 4 --usp 1 --ring 1 --enable-cpu-offload --text-encoder-tp-size 4 \
  --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-use-tiling \
  --diffusion-attention-backend FLASH_ATTN --disable-multithread-weight-load \
  --diffusion-compile-granularity regional --diffusion-compile-dynamic \
  --allowed-local-media-path /nfs-output --host 0.0.0.0 --port 42103 --trust-remote-code
```

测例与打分脚本在 `/nfs-output/h3_turbo_eval/`（`run_case.py`、`cases/`、`frames.sh`）。
