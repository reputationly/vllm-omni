# MiniMax-H3 Singularity v2 修复后续 — 交接文档 — 2026-10-24

接手前先读：[v2 出片崩坏定位与修复](MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md)。
本文只讲**还没做完的事**，以及做这些事需要知道的环境细节。

---

## 0. 一句话背景

v2 出片崩坏的根因是 `tools/minimax_h3/prune_partition_to_curve.py` 在权重和偏置分在不同分片时丢了
AdaLN 偏置（v2 上 16 个 block 中招）。工具已修，回归测试已补，生产链路制品已在修好的基座上重建，
t2va 八场景已验证恢复正常。**剩下的是复测、收尾和清理。**

---

## 1. 当前状态

**已完成**
- 工具修复：`tools/minimax_h3/prune_partition_to_curve.py` 第 220–223 行（未提交）
- 回归测试：`tests/tools/test_prune_partition_to_curve.py`（未提交；旧逻辑失败、新逻辑通过，ruff 干净）
- 重建的制品（都已验证）：
  ```
  /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias            剪枝 BF16
  /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN        + VDN 烘焙
  /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8   + INT8（生产候选，fl2va 形态）
  ```
- 验证结果：t2va 10 s 八场景，`/nfs-output/vdn-h3/scenario-v2/v2_fixbias/`
- 定位文档：`docs/MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md`（未提交）

**未完成**：见第 4 节任务清单。

---

## 2. 环境速查

### 机器

| 主机 | IP（服务监听用） | 说明 |
| --- | --- | --- |
| `gpu4` | 10.0.0.135 | 4×A100 40G，251 GB 内存 |
| `gpu10` | 10.0.0.126 | 同上 |
| `gpu6` | 10.0.0.251 | 10-24 已由用户重启，状态正常（4 卡空闲，内存 240 GB 可用），可以使用。之前宕机就是因为加载大检查点压垮了内存，用它时同样遵守第 3 节规则 |

- `ssh gpu4` / `ssh gpu10` 直接可用。`/nfs-data`、`/nfs-output` 只在 GPU 机器上挂载，本机没有。
- 本机没有 torch，所有数值脚本都要在 GPU 机器的容器里跑。
- 两台机器上都有 `gpustack-worker` 容器，**不要动它**。

### 镜像

```
crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-latest   vLLM-Omni 服务和数值脚本
crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/lightx2v:arm64-a100-latest    官方 Diffusers oracle（diffusers 0.40.0）
```

### 现成脚本（在 GPU 机器的 `/tmp` 下）

| 脚本 | 用途 |
| --- | --- |
| `/tmp/serve_split.sh` | 起服务。必填环境变量 `NAME`、`MODEL`、`DEPLOY`、`HOST_IP`；`VDN=1` 时还要 `LORA`，会自动加上 VDN 相关环境变量和 `--lora-path`。端口固定 40600 |
| `/tmp/post_json.py` | 发请求：`python3 /tmp/post_json.py http://<IP>:40600 <req.json> <resp.json>` |
| `/tmp/probe_run.sh` | 批量发请求：`bash /tmp/probe_run.sh <endpoint> <outdir> s1 s5 s7 ...`（请求文件取自 `/nfs-output/vdn-h3/scenario-v2/req/`） |
| `/tmp/vmetrics.sh` | 出片指标：`bash /tmp/vmetrics.sh a.mp4 b.mp4 ...`，输出平均亮度 Y 和运动量（×10）。**所有对比数字都用它算，保证口径一致** |

### 部署配置（GPU 机器 `/tmp` 下）

| 文件 | 用途 |
| --- | --- |
| `/tmp/probe_vdn8_fl2va_pruned.yaml`（gpu10） | 剪枝 + VDN 8 步，fl2va/t2va。修复后八场景就是用它跑的 |
| `/tmp/probe_fl2va_bf16.yaml` | BF16 基础链路，20 步，无 VDN |
| `/tmp/minimax_h3_ref2va_bf16_a100_40g.yaml` | ref2va BF16 |

仓库里对应的原始配置：`deploy-configs/minimax_h3_vdn8_fl2va_pruned_a100_40g.yaml`、
`deploy-configs/minimax_h3_vdn8_ref2va_pruned_a100_40g.yaml`、`deploy-configs/minimax_h3_fl2va_bf16_a100_40g.yaml`。
**先读文件头的注释**，里面有硬约束（例如 VDN 必须用 `VDN_WINDOW_ATTN`、ulysses/ring 必须为 1）。

### 起生产候选服务的完整示例（fl2va / t2va）

```bash
ssh gpu10
NAME=h3-fixbias MODEL=/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8 \
DEPLOY=/tmp/probe_vdn8_fl2va_pruned.yaml HOST_IP=10.0.0.126 VDN=1 \
LORA=/nfs-data/models/VDN-MiniMax-H3/stage-dmd-step-250-curve-v2-baked \
nohup bash /tmp/serve_split.sh > /tmp/serve_fixbias.log 2>&1 &
# 等 /tmp/serve_fixbias.log 里出现 "Application startup complete"（约 10–20 分钟）
```

`--lora-path` 必须指向 `stage-dmd-step-250-curve-v2-baked`：它只有 `linear_branch`，和制品里已经烘焙的
适配器配套，不会重复叠加。

### 请求文件

| 位置 | 内容 |
| --- | --- |
| `/nfs-output/vdn-h3/scenario-v2/req/s{1..8}.json` | t2va 八场景，10 s，8 步，seed 2200 |
| `/nfs-output/vdn-h3/scenario-v2/req/s5_5s.json` 等 | 5 s / 20 步等变体 |
| `/nfs-output/vdn-h3/scenario-v2/probe_ref2vTurbo4/req/ronin_{5s,10s}_*.json` | ref2va"浪人"，5 s 和 10 s。其中 `*_v2.json` 的 `save_result_path` 指向旧目录，复用时要改输出路径；步数按目标制品的 metadata 填 |
| `docs/MiniMax-H3-Singularity-v2-未剪枝接入-2026-10-22.md` §5.4–5.5 | fl2va 雪地图、S1 主视觉的用例说明；产物在 `/nfs-output/vdn-h3/task-compare/`。**原始请求 json 需要自己找**，找不到就按文档描述重建，并在结果里注明 |

---

## 3. 必须遵守的安全规则

1. **内存保护**：服务加载期间每 60 秒看一次 `free -g` 和 `/proc/pressure/memory`。若 `full avg10`
   连续 3 次超过 50，或可用内存低于 25 GB，立即 `timeout 60 docker kill <容器名>`，**不要用相同配置重试**，
   报告给负责人。gpu6 就是这样被压垮宕机的。
   - 能正常加载的：19.5 GiB INT8 剪枝制品、38 GB BF16 剪枝制品。
   - 会压垮机器的：62 GB BF16 未剪枝、44 GB 未剪枝 INT8（TP4 加载）。**除非负责人明确同意，否则不要加载。**
2. **一台机器同时只跑一个服务。**
3. **`pkill -f` 的模式会匹配到 ssh 自己的命令行**，把会话杀掉。写成 `pkill -f "bash /tmp/[w]ait_run.sh"` 这种形式。
4. **不要修改或删除 `/nfs-data/models` 下已有的目录**。新产物一律建新目录；探针目录命名为 `_probe-*`，并写 `README.probe` 说明来源。
5. **不要碰 `gpustack-worker` 容器。**
6. **不要提交代码，不要推送**，除非负责人或用户明确要求（见任务 T5）。
7. 做完把自己起的容器都停掉，产物留着。

---

## 4. 任务清单

按优先级排序。标 ⚠️ 的需要先找用户确认，不能自行决定。

### T1　补建 ref2va 形态的生产候选目录（简单）

**目标**：做出 `MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8-ref2va`，供 ref2va 服务使用。

**做法**：照着旧的那一对目录做：
```
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-VDN-INT8          fl2va 形态
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-VDN-INT8-ref2va   ref2va 形态
```
已确认两者的关系：
- `transformer/` 下的分片是**硬链接**（inode 相同）。`config.json` 也照此处理，具体是硬链接还是复制，先 `stat` 确认。
- 兄弟组件（`audio_vae`、`processor`、`text_encoder`、`tokenizer`、`video_vae`）是指向
  `/nfs-data/models/MiniMax-H3/Ref2VA/...` 的**软链接**（fl2va 形态指向 FL2VA）。
- `model_index.json` 是独立文件，和 fl2va 版相比只有三处不同：`partition: ref2va`、`tasks: ["ref2va"]`，
  并多了 `base_schedule: [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]`。

修复后 fl2va 版的 `model_index.json` 已确认与旧 fl2va 版一致，所以新 ref2va 版的 `model_index.json`
可以直接复制旧 ref2va 版的。

**验收**：
- `diff` 新旧 ref2va 目录的 `model_index.json`，结果为空。
- 新目录 `transformer/` 下每个文件的 inode 与 fixbias fl2va 版相同。
- 用 ref2va 配置能起服务。

### T2　图像条件任务复测（主要工作）

**目标**：确认修复后的制品在 fl2va 和 ref2va 上也正常。修复前只测过 t2va。

**用例**（每条都跑 5 s 和 10 s）：
1. ref2va 浪人：`probe_ref2vTurbo4/req/ronin_*.json` 里的 prompt 和参考图（`_files/ex0-ronin_first.png`）
2. fl2va 雪地图
3. fl2va S1 主视觉

**对照**：同一请求分别在 v1.3 生产制品和 v2 修复版上跑。v1.3 制品：fl2va 用
`/nfs-data/models/MiniMax-H3-Singularity-VDN-INT8`，ref2va 用 `MiniMax-H3-Singularity-VDN-INT8-ref2va`
（这个目录只有 4 KB，可能是链接目录，先 `ls -la` 确认能用）。

**输出**：`/nfs-output/vdn-h3/scenario-v2/v2_fixbias_img/{v13,v2fix}/`，每个目录写 `README.probe`，记下完整命令。

**汇报内容**：
- 一张表：用例 × 时长 × 制品，填 `vmetrics.sh` 的亮度和运动量。
- 每条片子在 25% / 50% / 75% 处各截一帧 PNG：`ffmpeg -ss <秒> -i x.mp4 -frames:v 1 x_f50.png`。
- 对 fl2va **不要只看首帧相关性**，fl2va 本来就会把首帧钉成输入图。要看中后段的帧。

**注意**：ref2va 和 fl2va 用不同的部署配置，起服务前读配置文件头的注释。VDN 对 fl2va 和 ref2va
属于"未训练任务"，需要 `VLLM_OMNI_VDN_ALLOW_UNTRAINED_TASKS=1`（`serve_split.sh` 在 `VDN=1` 时会自动加）。

### T3　排查还有没有别的制品是坏工具产出的（已完成一次，留作复查方法）

**目标**：确认除 v2 外，没有其他制品是修复前的 `prune_partition_to_curve.py` 产出的。

**做法**：这个工具会在 `transformer/config.json` 里写 `_curve_fit` 字段。在 gpu10 上执行：
```bash
cd /nfs-data/models
for d in */; do f="$d/transformer/config.json"; [ -f "$f" ] && grep -q _curve_fit "$f" && echo "$d"; done
```
**2026-10-24 已在 gpu10 上跑过一次**，结果只有 v2 相关目录：
```
MiniMax-H3-Singularity-v2-pruned-r8/                    旧坏制品
MiniMax-H3-Singularity-v2-pruned-VDN/                   旧坏制品
MiniMax-H3-Singularity-v2-pruned-VDN-INT8/              旧坏制品
MiniMax-H3-Singularity-v2-pruned-VDN-INT8-ref2va/       旧坏制品
MiniMax-H3-Singularity-v2-pruned-r8-fixbias/            修复后
MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN/        修复后
MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8/   修复后
_probe-v2pr8-officialG1/、_probe-v2pr8-officialG3/       由旧坏制品派生的探针
```
所以目前没有发现其他受影响的制品。以后再有人用这个工具产出新制品，或者有新目录出现，重跑一遍上面的命令即可。

**如果出现其他目录**：
1. 看文件时间：早于 2026-10-24 的修复就可疑。
2. 用定位文档 3.8 节的方法逐 block 核对调制。脚本 `h3_modcheck.py` 只在本机 `/tmp` 下有，需要先拷到 GPU 机器；
   它把未剪枝源写死成 v2，要先改脚本顶部的 `UNP` 路径，再通过环境变量 `H3_PRUNED` 指定剪枝目录。
3. 汇报结果，不要自行处理。

### T4　更正旧文档（简单）

**目标**：避免别人读到 10-23 和 10-22 两份文档里已被推翻的结论。

**做法**：在下面两份文档**开头**各加一段更正说明，不改动原文正文：
- `docs/MiniMax-H3-Singularity-v13-vs-v2-对比-2026-10-23.md`
- `docs/MiniMax-H3-Singularity-v2-未剪枝接入-2026-10-22.md`

内容包括：
1. 指向 `MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md`。
2. 列出被推翻的结论（见定位文档第 6 节）。
3. 说明文中所有 `MiniMax-H3-Singularity-v2-pruned-*` 制品都有偏置缺失的 bug，相关出片数据不能作为 v2 的真实表现。
4. 10-22 文档 §3 里"组 64 有 65/250 层"是错的，正确数字是 50 层（另有 200 层组 256）。

写法参考仓库里已有的 `docs/MiniMax-H3-加速优化-交接-2026-10-17-复核更正.md`。

### T5　⚠️ 提交代码（需用户同意后才能做）

**范围**（只提交这些）：
```
tools/minimax_h3/prune_partition_to_curve.py
tests/tools/test_prune_partition_to_curve.py
docs/MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md
docs/MiniMax-H3-Singularity-v2-修复后续-交接-2026-10-24.md
（T4 改过的两份文档）
```

**不要顺手提交**工作区里其他已修改或未跟踪的文件：`vllm_omni/config/omni_config.py`、
`vllm_omni/config/stage_config.py`、`vllm_omni/diffusion/data.py`、`vllm_omni/diffusion/diffusion_engine.py`、
`tools/minimax_h3/convert_comfy_convrot_to_partition.py`、`tools/minimax_h3/verify_partition_against_comfy.py`、
`tests/tools/test_convert_comfy_convrot.py`，以及其他 docs。这些是此前别的工作留下的，是否提交由用户决定。

**提交前**：在 GPU 机器的 vllm-omni 容器里跑
`pytest tests/tools/test_prune_partition_to_curve.py tests/tools/test_convert_comfy_convrot.py -q`，
并对改动的 py 文件跑 `ruff check` 和 `ruff format --check`。提交信息格式按仓库惯例（先看 `git log`）。

### T6　（可选）把调制核对并进剪枝工具

**目标**：剪枝工具现在的自检和输出共用同一个偏置，查不出这类错误。应改成出厂时独立核对：对每个 AdaLN 层，用**未剪枝源**
的 `W @ silu(temb(t)) + b` 与剪枝结果 `W' @ c(t) + folded_bias` 在若干 t 上比较，超阈值就报错退出。

**参考**：本机 `/tmp/h3_modcheck.py` 的 `exact()` 和 `pruned()` 两个函数。

**验收**：在回归测试里加一条用例：人为把一层的 `folded_bias` 改坏，工具必须报错退出。

这项改的是工具逻辑，做之前先和负责人对一下设计。

### T7　⚠️（可选，低优先级）未剪枝 v2 VDN 是否也偏暗

未剪枝 v2 VDN 制品（`MiniMax-H3-Singularity-v2-VDN-INT8`）不经过剪枝工具，不受这个 bug 影响，但它以前的出片也偏暗
（浪人 5 s 亮度 29 对 v1.3 的 54）。原因可能是 v2 本身偏暗约三成，加上 VDN 迁移的损失，但没有单独确认。
这个制品 44 GB，加载会压垮机器，**必须先得到同意**，并确定内存方案后才能做。

---

## 5. 需要用户或人工决定的事（不要自己动手）

| 事项 | 说明 |
| --- | --- |
| 旧坏制品怎么处理 | `MiniMax-H3-Singularity-v2-pruned-r8`、`-pruned-VDN`、`-pruned-VDN-INT8`、`-pruned-VDN-INT8-ref2va`：删除、改名，还是放一个 `README.BROKEN` 说明。没有确认前一律不动 |
| 探针目录清理 | `/nfs-data/models/_probe-*` 共 8 个，每个几十 GB。删前先 `du -sh` 列出大小，交给用户确认 |
| 输出目录清理 | 激活导出 `/nfs-output/vdn-h3/scenario-v2/actdump/`（4.6 GB）和 `actdump2/`（14 GB）；oracle 用的 v2 转换权重 `/nfs-output/h3_diffusers_oracle/v2/`（62 GB），以后还要跑 oracle 对照的话最好保留。是否删除，由用户决定 |
| v2 是否上线 | 等 T2 结果出来，由用户结合主观画质决定。修复后的 v2 整体仍比 v1.3 暗，s1、s7 尤其明显，这是 v2 的风格，需要人看片判断能不能接受 |

---

## 6. 已知坑

- **对比口径要一致**：时长、步数、seed、分辨率、制品、注意力后端、推理契约都要记全。缺一项的数据点不要拿来下结论。
  这次就有一条"v2 未剪枝 + 20 步"因为配置没记录而作废。
- **fl2va 首帧必然像输入图**，首帧相关性不能代表整段画质。
- **服务加载要 10–20 分钟**，期间进度条可能在 65% 左右停很久，这是正常的；先看内存压力，再判断是不是卡死。
- **服务启动失败（超时、EOFError）不等于模型有问题**，要和出片质量问题分开记录。
- 被 ⚠️ 标记的事，以及任何删除、提交、加载 44 GB 以上未剪枝制品的操作，**先问**。
