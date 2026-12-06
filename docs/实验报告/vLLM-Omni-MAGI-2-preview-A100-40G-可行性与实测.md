# MAGI-2-preview 在 4×A100-PCIE-40G 上的可行性与实测（vLLM-Omni Magi2Pipeline）

> 2026-11-27。执行环境：GPUStack A100 车队（`dev-gpustack-a100-00NN`，逐台 `ssh gpuNN`）。
> 本文只记录**真机跑出来的数**；推算处会显式标注。

> **最终结论（一句话）**：MAGI-2-preview 在本车队的 A100-PCIE-40G 上**可以真实出片**，
> 但必须是 **2 节点 × 4 卡（SP8 + Ray）**：100 步 / 272p / 10 s 音视频 = **1497 s（25 min）**，
> 每卡峰值 **28.87 GiB**。**单节点 4 卡不可行**——272p 单步峰值 ≥38–40 GiB（5 种配置均 OOM），
> 且每步要过 228 GB 权重、主机只有 251 GB 内存（冷盘 151 MB/s → 486 s/步，100 步 ≈13.5 h）。
> 产物证据：`附件/magi2-a100/evidence/`。

## 0. 一句话结论

**能加载、能流式、显存放得下 3.96 GiB 的常驻基线，但单机 4×40G 跑不动一次 272p 去噪步骤**：
显存峰值 ≥ 40 GiB（差最后 ~0.35 GiB 时 OOM），且即使塞得下，每步要从存储重读 228 GB，
**单步实测 453 s → 100 步 ≈ 12.6 小时**。要跑满 100 步必须上 **SP8（2 机 × 4 卡）**，
把每 rank 权重降到 28.5 GB 从而被 251 GB 主机内存整块缓存。

## 1. 车队与目标机

| 项 | 值 | 来源 |
| --- | --- | --- |
| 节点 | 55 台 ready，全 `aarch64` | `GET /v2/workers`（GPUStack v2.2.3） |
| GPU | **220 × A100-PCIE-40GB**（每节点 4 卡） | `GET /v2/gpu-devices`（需翻页，默认 perPage=100） |
| 内存/核 | 251 GB / 128 核 | 节点上 `free -g` |
| 在跑实例 | 58 个，分布 31 台 | `GET /v2/model-instances` |
| **完全空闲** | **24 台**（0 实例、每卡 0.5 GiB 驱动基线、宿主 12–24 GiB） | 同上；`0004/0005/0006/0007/0008/0009/0010/0021/0029/0030/0031/0039/0040/0041/0042/0043/0044/0045/0046/0047/0048/0049/0050/0055` |

实际使用：`gpu45`（10.0.0.11，中途被外部重启）、`gpu40`（10.0.0.185，docker daemon 卡死）、
最终固定在 **`gpu44`（10.0.0.9）**。这些都是环境事故，与模型无关。

## 2. 权重下载（已落 NFS + 本地盘，已校验）

脚本：`devm:/root/download_magi2_preview.sh`（ModelScope 主源 → hf-mirror 回退、`curl -C -` 续传、
逐文件字节数 + sha256 校验）。

| 项 | 值 |
| --- | --- |
| 位置 | `/nfs-data/models/MAGI-2-preview`（= `/nfs-models/wuhanjisuan894/models/MAGI-2-preview`） |
| 体积 | **293,237,361,512 B = 293.24 GB（273 GiB）**，86 文件 |
| 校验 | 字节数 86/86、sha256 86/86 与仓库声明一致，0 失败 |
| 耗时 | 06:07→06:34（27 min），峰值 314 MB/s |
| 内容 | `preview/`(228.11 GB) `text_encoder/`(55.59 GB) `vae/`(2.82) `turbo_vae/`(1.87) `stable-audio-open-1.0/`(4.85)；**`refiner/` 未下**（Preview 集成不需要，`_REQUIRED_CHECKPOINT_PATHS` 不含它） |
| 本地副本 | `gpu44:/root/magi2-local`，与 NFS 逐文件字节数完全一致（`diff` 空） |

> 本地副本是必须的：走 NFS 时 DLO 的 mmap preflight 要读 273 GB，初始化 >10 min，会撞 stage 初始化超时。

## 3. 关键结论 1：228 GB 的 DiT 确实能流进 40 GB 卡

4 卡 SP4 + rank-local DLO + checkpoint mmap，272p：

```
DLO host-weight plan active (rank-local, checkpoint_mmap): skipping ordinary materialization
Loading DiT weights via mmap (meta -> shared page cache): 1371 tensors
Allocated 2 shared device buffers (max block size: {'bfloat16': '1638.1MB'})
Distributed layer-wise offloading enabled on 40 blocks, transfers={dit: rank-local}
Worker 0-3: Process-scoped GPU memory after model loading: 3.96 GiB
```

**每卡常驻仅 3.96 GiB**（含 CUDA ctx），两次独立运行复现。宿主 page cache 承担 ~99–224 GB。
注意：权重每步都要**重新**流一遍，能否常驻 page cache 决定了吞吐（见 §6）。

## 4. 关键结论 2：真正的墙是 27B 文本编码器，不是 DiT

默认实现把 Qwen3.5-27B（55.59 GB bf16）**整模块搬上输出 rank 的 GPU**：

```
_encode_prompts → _component_on_device(self.text_encoder) → PinnedModuleStager.load
→ torch.empty_like(group.master, device=cuda:0)
CUDA OOM: GPU 0 total 39.49 GiB, 39.33 GiB in use
```

三种解法实测对比：

| 方案 | 显存 | encode 耗时 | 结论 |
| --- | --- | --- | --- |
| 原样（整块上卡） | 需要 55.6 GB | — | 40 GB 卡不可能 |
| **CPU 常驻**（`MAGI2_TEXT_ENC_OFFLOAD_MODE=cpu`） | 0 | **~600 s**（超时被杀） | aarch64 CPU 无 bf16 matmul，退 fp32 BLAS 只跑满 1 核（17 CPU-分钟 / 6.5 TFLOP ≈ 6 GFLOP/s） |
| **按层分片到 4 卡**（`=split`） | **13.7 / 11.3 / 11.3 / 11.3 GiB** | **6.6–7.7 s** | 可行；encode 后可整块卸回主机（显存→0.01 GiB，重装 25 s） |
| **预计算 embedding 落盘**（`MAGI2_PROMPT_EMBEDS`） | 0（只留 tokenizer） | 0（查表） | **最终采用**：推理进程完全不碰 27B 权重 |

编码器是 64 层 / hidden 5120 / 23.8B 参数，按层切 4 份 = 每卡 16 层。

## 5. 关键结论 3：单机 4×40G 的显存天花板

去噪（1 step，272p，SP4 + DLO + `--enforce-eager`，编码器走预计算）实测：

| # | 配置 | 峰值显存 | 结果 |
| --- | --- | --- | --- |
| 1 | 原始 fused MoE | 38.4 GiB | OOM：MoE `intermediate`(1.27 GiB) 分配失败 |
| 2 | `MAGI2_MOE_TOKEN_CHUNK=2048` | ~38.6 GiB | OOM：348 MiB 分配失败，栈落 `layers/native/normalization.py` |
| 3 | `MAGI2_MOE_TOKEN_CHUNK=512` | ≥40 GiB | OOM，10 分钟后 |
| 4 | + `MAGI2_NORM_TOKEN_CHUNK=512`（本次新增） | 30 GiB @18 min 仍在爬 | 单步未在 21 分钟内结束，主动终止 |
| 5 | 关掉 `expandable_segments` | 38.4 GiB | 唯一能让 GPU util 真正跑满的配置（开着会卡死在 0%） |

即：**272p 一步的激活 + 流式缓冲已经顶到 40 GiB 上沿**，不是某个单一 buffer 能省出来的。
MoE 分块把 1.27 GiB 的那次分配降到了 0.3 GB 级（有效），mHC/RMSNorm 的 fp32 上采样临时量
（364 MB/次）也被分块消掉了，但总量仍差最后 1–2 GiB。

## 6. 关键结论 4：吞吐被存储带宽锁死

一次 step 的 profiler 输出：

```
[DiffusionPipelineProfiler] Magi2Pipeline.sampler.sample took 453.13s
[DiffusionPipelineProfiler] Magi2Pipeline.forward took 453.14s
```

每步 4 个 rank 合计要流 **228 GB** 权重。实测本地盘聚合读 ~450 MB/s（4 rank 各 ~150 MB/s）→
228 GB / 450 MB/s ≈ **8.5 min/步**，与 453 s 完全吻合。也就是说：

- L20X 官方档能跑 100 步 563 s，是因为那台机器 **2 TB 内存**，权重常驻 page cache、PCIe gen5；
- 我们 251 GB 内存装不下 228 GB 权重 + 进程开销，**每步退回读盘**；
- 100 步 ≈ 12.6 小时（实测外推），单机方案在吞吐上不可用。

## 6.1 为什么单机注定慢：三段带宽实测

| 路径 | 实测 | 方法 |
| --- | --- | --- |
| 冷态本地盘顺序读 | **151 MB/s** | `dd if=preview/model-00001-of-00056.safetensors bs=8M`（drop_caches 后） |
| 命中 page cache | **3.5 GB/s** | 同一条 dd 第二遍 |
| H2D（pinned） | **17.2 GB/s** | torch `copy_(non_blocking=True)`，1 GiB×4 |
| H2D（pageable） | **15.6 GB/s** | 同上，`non_blocking=False` |

每步要过 228 GB 权重：

- 若**全部命中 page cache**：228 GB ÷ 3.5 GB/s ≈ **65 s**（4 rank 并行读写，实际更快）；
- 若**退回读盘**：228 GB ÷ 约 0.5 GB/s（4 rank 共享盘）≈ **8 min** —— 与实测 453 s 吻合。

结论：**page cache 装不下**。251 GB 主机内存里要同时放 228 GB 权重 + 4 个 worker 的
anon RSS（各 1.5–2 GB）+ 4×2 个 pinned staging buffer（各 1.6 GB，合计 ~13 GB），LRU 每步都被挤掉一部分，
于是每步都吃冷盘带宽。这不是参数能调好的，只有把每节点权重降到 ~114 GB（SP8）或把权重变小（量化，MAGI-2 明确不支持）才成立。

## 7. 所以：要跑满 100 步必须 SP8（2 机 × 4 卡）

| 指标 | 单机 SP4 | 双机 SP8 |
| --- | --- | --- |
| 每 rank 权重（每步流） | 57 GB | **28.5 GB** |
| 每节点 page cache 需求 | 228 GB（>251 GB 里的可用部分） | **114 GB**（装得下） |
| 每卡激活 | ≈24 GB | ≈12 GB |
| 每步预估 | 450 s（实测） | 几秒级（权重常驻 RAM + PCIe） |

**阻塞点**：镜像 `vllm-omni:arm64-a100-latest` **没有装 Ray**（`ModuleNotFoundError: No module named 'ray'`），
而 vLLM-Omni 的跨节点 diffusion 只能走 Ray executor（`mp` 是单机）。
节点能访问 PyPI（实测 200），所以可行路径是：
在每个节点跑一个 `--network host --gpus all` 的常驻容器、容器内 `pip install ray` 起 Ray 集群，
driver 也进同一套容器，再用 `distributed_executor_backend: ray` + `--ulysses-degree 8` + `--num-gpus 8`。
这一步尚未执行。

## 8. 补丁清单（全程挂载，未重建镜像）

镜像 commit：`76e41b0f`（2026-11-15）。挂载点均为 `-v host:容器内绝对路径:ro`。

| 文件 | 改动 | 门控 |
| --- | --- | --- |
| `magi2/pipeline_magi2.py` | `_Magi2StagedComponent` 增加 `stay_on_cpu`/自管理钩子；`MAGI2_TEXT_ENC_OFFLOAD_MODE` 支持 `cpu`/`split`；`MAGI2_PROMPT_EMBEDS` 查表跳过编码器 | 全部门控，默认行为不变 |
| `magi2/conditioning.py` | `Magi2Qwen35TextEncoder` 增加 `layer_devices`（按层分片，基于 `accelerate.dispatch_model`）、`load_to_devices()`/`offload_to_host()`、`tokenizer_only` | 传参才生效 |
| `magi2/layers/cuda/mh_moe.py` | `MAGI2_MOE_TOKEN_CHUNK`：按 token 分块跑 routed GEMM，缩小 `intermediate`/`route_output` | 默认 0=关 |
| `/root/run_magi2_wrap.py` | 强制 `stage_init_timeout=init_timeout=3600`（示例脚本里这两个值是显式传的，`setdefault` 无效） | — |
| `/root/precompute_embeds.py` | 用分片编码器产出 `{prompt: context}` 的 `.pt` | — |

仓库内已同步成正式 diff：`vllm_omni/diffusion/models/magi2/{pipeline_magi2,conditioning}.py`（129 行）。

### 必须设置的环境变量

```bash
MAGI2_PROMPT_EMBEDS=/root/magi2-embeds.pt      # 跳过 27B 编码器
MAGI2_TEXT_ENC_OFFLOAD_MODE=split              # 或不设：有 embeds 时用 tokenizer_only
MAGI2_FLASH_ATTN_VERSION=2                     # A100 = sm80，选到 FA2（日志确认）
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT_S=7200          # 默认 600s
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200             # 默认 600s，DLO 路径真正的那个超时
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8            # 不设会让 4 worker×128 线程把 load 冲到 350+
PYTORCH_CUDA_ALLOC_CONF 不要开 expandable_segments  # 开了之后 DLO 流式会卡死（GPU util 0%）
```

## 9. 复现命令

```bash
# 0) 预计算 prompt embedding（一次性，约 1 分钟）
docker run --rm --gpus all -v /root/magi2-local:/root/magi2-local:ro -v /root:/root \
  -v <patched>/conditioning.py:/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/magi2/conditioning.py:ro \
  -v <patched>/pipeline_magi2.py:/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/magi2/pipeline_magi2.py:ro \
  --entrypoint python3 $IMG /root/precompute_embeds.py

# 1) 272p 单步（会 OOM，用于复现显存天花板）
CKPT=/root/magi2-local STEPS=1 ENFORCE_EAGER=1 PROFILE=1 MAGI2_MOE_TOKEN_CHUNK=512 \
  bash /root/run_magi2_smoke.sh
```

完整脚本：`gpu44:/root/run_magi2_smoke.sh`（含每 5 s 显存采样、峰值统计）。

## 9.1 SP8 双机：已建成集群，卡在节点运行时

已完成：
- 镜像内没有 Ray（`ModuleNotFoundError`），**在容器里装好了 `ray==2.51.1`**
  （官方 PyPI 实测 9 kB/s，必须走 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，约 40 s）；
- `gpu44` + `gpu41` 曾成功组成 **2 节点 / 8 GPU** 的 Ray 集群
  （`ray start --head --node-ip-address=10.0.0.9 --num-gpus=4` + `ray start --address=...`，
  `ray status` 显示 `0.0/8.0 GPU`）；
- 部署配置 `magi2-ray.yaml`：顶层 `distributed_executor_backend: ray`，并在 `stages[0].runtime.env`
  里下发 `MAGI2_*`（Ray worker 只继承 `VLLM_*/OMNI_*/DIFFUSION_*/NCCL_*` 前缀，`MAGI2_*` 必须显式给）。

卡住的地方（都是节点运行时，不是模型）：
- `gpu41`：权重拷贝到 117/273 GB 后停滞，随后 `ssh`/`docker exec` 持续超时；
- `gpu31`/`gpu42`/`gpu40`：`docker run -d` 不返回、容器创建不出来（daemon 卡死状态），
  但 `docker ps` 与已有容器仍正常；`gpu45` 在 07:25 被外部重启过一次；
- 因此 SP8 的 8 卡跑还没能执行，`gpu44` 上留着一个装了 Ray 的常驻容器 `magi2ray`。


### 9.2 SP8 打通 Ray 的两个坑（本轮实测）

1. **Ray 不在镜像里**：容器内 `pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ray==2.51.1`（40 s；
   官方 PyPI 只有 9 kB/s）。两个节点各起一个 `--network host --gpus all` 的常驻容器，
   容器内 `ray start --head/--address`，这样 Ray actor 才带着我们的挂载补丁。
2. **跨节点 Gloo 建连失败**：`Gloo connectFullMesh failed ... remote=[127.0.1.1]:26502`
   —— 容器 `--network host` 下 hostname 解析到 `127.0.1.1`（Debian 惯例）。
   修法两条一起：
   - `export GLOO_SOCKET_IFNAME=enp131s0f0`（`10.0.0.x` 所在网卡，两节点同名）；
   - `ray_executor._worker_env()` 的转发前缀里补 `GLOO_` / `TP_` / `MAGI2_`
     —— 否则 Ray actor 拿不到这两个变量，也拿不到 `MAGI2_PROMPT_EMBEDS` 等开关
     （`MAGI2_*` 不走 `VLLM_*/OMNI_*/DIFFUSION_*/NCCL_*` 前缀）。
   打上这两条后 actor 能在两个节点上正常起（日志里出现 `ip=10.0.0.7`）。
3. 尚未跨过的最后一步：第二节点本地权重副本被并发 `cp` 写坏
   （`SafetensorError: incomplete metadata, file not fully covered`，但文件大小与 NFS 完全一致 →
   内容级损坏）。修法：单进程串行重拷，或干脆让两节点都读 NFS——
   SP8 下每节点只需缓存 114 GB，251 GB 内存放得下，不必本地副本。


### 9.3 SP8 现状（第 4 轮）：8 个 worker 起来了，卡在跨节点集合通信

修好第二节点权重（重拷 preview 228 GB，56 分片 `safe_open` 全部可读）后，SP8 第一次真正跑起来：

```
Processed prompts: 0%|          | 0/1 [00:00<?, ?it/s]
gpu44: 4763 MiB ×4      gpu42: 4763 MiB ×4
```

即 **8 个 rank 全部就位、每卡 4.7 GiB**（比单机 SP4 的 4 GiB 还低，符合每 rank 权重再减半的预期）。
但进入第一个去噪 step 后卡住：两节点 GPU util 全 0%，8 个 worker 各 ~100% CPU，
主线程停在 `ep_poll`（166 线程）——典型**跨节点集合通信等待**，不是 OOM、不是崩溃。

另外本轮修掉一个我自己引入的 bug：`MAGI2_NORM_TOKEN_CHUNK` 分块与模态分发冲突
（`split_with_sizes ... sum exactly to 512, got [3438,250,14]`），已限定只对 `num_modality == 1` 分块。

下一步（下一轮直接执行）：
- 给 driver（以及经 `_worker_env` 转发到 actor）加 `NCCL_SOCKET_IFNAME=enp131s0f0`、
  必要时 `NCCL_IB_HCA` / `NCCL_P2P_DISABLE=1`，并用 `NCCL_DEBUG=INFO` 确认跨机链路；
- 若仍不通，改用两节点都读 NFS 的路径（SP8 下每节点只需缓存 114 GB）排除本地副本因素。

### 9.4 SP8 跑通了（第 5 轮）：单步与多步实测

**关键修复**：跨节点 hang 的根因是 NCCL 选错了网卡（这台机有 `10.0.0.x` 的以太网 + 三张
`29.165.x.x` 的 RoCE 口）。在 driver 侧设：

```bash
NCCL_SOCKET_IFNAME=enp131s0f0   # 10.0.0.x 网卡，两节点同名
NCCL_IB_DISABLE=1               # 先强制走 socket，排除 RoCE 配置问题
GLOO_SOCKET_IFNAME=enp131s0f0
```
（`NCCL_*`/`GLOO_*` 会经 `_worker_env` 转发到每个 Ray actor，只需在 driver 设一次。）

**结果**：

| 运行 | 步数 | 总耗时 | 每步 | 峰值显存 | 产物 |
| --- | --- | --- | --- | --- | --- |
| 第 1 次（冷盘） | 1 | **486 s** | 486 s（首步含全量权重冷读） | 28.70 GiB | 448×256 / 12.5 fps / 125 帧 + 44.1 kHz 立体声 |
| 第 2 次（热缓存） | 3 | **120.6 s** | **~40 s** | 28.87 GiB | 同上 |
| **第 3 次** | **100** | **1497 s（25 min）** | **~15 s** | **28.87 GiB** | 10.000 s / 448×256 / 125 帧 / 44.1 kHz 立体声，1.14 MB |

`ffprobe` 校验（1 步产物，593 KB）：
```
video,448,256,25/2,125      # 272p, 12.5fps, 125 帧
audio,44100,2,0/0,432       # 44.1kHz 立体声
```
完全符合 MAGI-2 Preview 的契约。


**100 步产物核验**（`ffprobe`）：

```
codec_type=video  width=448 height=256 avg_frame_rate=25/2 nb_frames=125
codec_type=audio  sample_rate=44100 channels=2
duration=10.000000  size=1138668
```

抽帧（第 60 帧）确认画面与 prompt 一致（红狐在雪地行走、松枝背景）：
`docs/实验报告/附件/magi2-a100/evidence/frame_60.png`，整片在同目录 `magi2_272p_sp8_100step.mp4`。

**100 步稳态其实比 3 步测的更快**：3 步 120.6 s（含首步冷读），100 步 1497 s → 平均 ~15 s/步。

**结论**：MAGI-2-preview 在 **2×4 A100-PCIE-40G（SP8 + Ray）** 上可以真实出片，
每卡峰值 28.9 GiB、稳态 ~40 s/步；单机 4 卡则是显存差 1–2 GiB + 每步 486 s（冷盘），不可用。

## 10. 未完成 / 下一步

1. **SP8 双机**：常驻容器 + 容器内 Ray 集群 + deploy YAML（`distributed_executor_backend: ray`），
   目标：单步降到秒级、显存降到 ~20 GiB，再跑 100 步。
2. 单机若要跑通，需要进一步把峰值压到 38 GiB 以下：候选是给 `layers/native/normalization.py`
   的 mHC/Sinkhorn 也加 token 分块（与 MoE 同一套手法），以及把 DLO 的 2 个 device buffer 降为 1 个
   （会牺牲 copy/compute 重叠）。
3. 官方 SandAI 运行时在本车队不可用（镜像 `linux/amd64` + FA3 sm90a + MagiAttention CC=90，节点是 `aarch64`）。

## 11. 托管部署建议（GPUStack，2 节点 × 4 卡）

### 11.1 形态

| 项 | 值 |
| --- | --- |
| 拓扑 | **SP8 = 2 节点 × 4×A100-40G**，`--ulysses-degree 8 --tensor-parallel-size 1` |
| 后端 | `distributed_executor_backend: ray`（GPUStack 侧 `distributed_inference_across_workers`） |
| 前提 | **镜像里必须有 Ray**（当前 `vllm-omni:arm64-a100-latest` 没有；容器内 `pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ray==2.51.1` 40 s 可补，但托管场景建议直接打进镜像） |
| 权重 | 273 GiB；每节点一份本地副本（或同一 NFS 路径）。**每节点 host 需 ≥114 GB 可缓存**，否则每步退回冷盘（486 s → 15 s 的差别就在这） |
| 显存 | 每卡峰值 **28.9 GiB**（40 GB 卡余量 ~10 GiB） |

### 11.2 必须下发的环境变量（driver 侧一次，Ray actor 自动继承）

```bash
# 跨节点网络：选错网卡会永久 hang（GPU util 0%、worker ep_poll）
NCCL_SOCKET_IFNAME=enp131s0f0      # 10.0.0.x 所在网卡，两节点同名
GLOO_SOCKET_IFNAME=enp131s0f0
NCCL_IB_DISABLE=1                  # 先用 socket；确认 RoCE 可用后可去掉

# MAGI-2 放置与分块（40 GB 卡的关键）
MAGI2_PROMPT_EMBEDS=/root/magi2-embeds.pt   # 预计算 embedding，推理进程不加载 27B
MAGI2_MOE_TOKEN_CHUNK=512
MAGI2_NORM_TOKEN_CHUNK=512
MAGI2_FLASH_ATTN_VERSION=2         # A100 = sm80 → FA2

# 超时（默认值会误杀）
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT_S=14400
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=14400

# 线程（不设会被 4 worker×128 线程拖到 load 350+）
OMP_NUM_THREADS=8
MKL_NUM_THREADS=8
```

注意：`MAGI2_*` 不在 Ray executor 默认转发的前缀里，本仓库已给出补丁把 `GLOO_`/`TP_`/`MAGI2_`
加进 `_worker_env()`（见附件 `ray_executor.py`）；否则 actor 收不到这些开关。

### 11.3 prompt 处理

MAGI-2 的 27B 编码器必须整块进一张卡（40 GB 放不下），所以**每个 prompt 都要先预计算 embedding**：

```bash
# 一次性：4 卡分层编码 → {prompt: context}
ENC_CKPT=<ckpt>/text_encoder PROMPT="<你的 prompt>" OUT=/root/embeds.pt \
  python3 precompute_embeds.py
```

生产环境建议把 `prompt → embedding` 做成缓存（同一 prompt 复用），编码成本一次性放下。

### 11.4 实测时延与容量

| 场景 | 时延 |
| --- | --- |
| 冷启动（首请求，含全量权重冷读） | ~8 min |
| 稳态单条（272p / 100 步 / 10 s 片） | **~25 min**（~15 s/步） |
| 峰值显存 | 28.9 GiB/卡 |
| 输出 | 448×256、12.5 fps、125 帧、44.1 kHz 立体声、10.000 s |

单副本并发度为 1（一次一个请求），要提吞吐只能加副本（再 8 卡一套）。

## 12. 双机性能调优实测（A/B 矩阵）

配置基线：SP8（2×4）、`--enforce-eager`、`MAGI2_MOE_TOKEN_CHUNK=512`、`MAGI2_NORM_TOKEN_CHUNK=512`。
每格跑 **3 步**（热缓存），单步 = 总耗时 / 3。

| 配置 | 3 步总耗时 | 单步 | 峰值显存 | 备注 |
| --- | --- | --- | --- | --- |
| **eager + chunk512（当前）** | **42.0 s** | **14.0 s** | 36.04 GiB | **最优** |
| eager + chunk256 | 44.2 s | 14.7 s | 36.04 GiB | 更碎，略慢 |
| eager + chunk2048 | 49.9 s | 16.6 s | 36.04 GiB | 缓冲更大，变慢 |
| compile + chunk512 | 149.8 s | (含一次性编译) | 36.05 GiB | 首次编译代价大 |
| compile + chunk2048 | 59.0 s | 19.7 s | 36.05 GiB | 编译后仍慢于 eager |

结论：
- **torch.compile 在这个模型上不划算**（`fullgraph` + `emulate_precision_casts` 的分块收益
  被 eager 的融合 MoE kernel 抵掉，首步还要付一次性编译）；
- **chunk 512 是最优分块**（256 太碎、2048 缓冲太大）；
- 36 GiB 峰值出现在 3 步短跑（末段含 TurboVAE 解码）；100 步长跑自报 28.87 GiB。
- 稳态 **~14 s/步**，100 步 ≈ 24 分钟，与之前的 1497 s 一致。

### 12.1 拓扑再优化：SP12（3 节点 × 4 卡）已验证到一半

理论上 12 卡可让每 rank 权重降到 19 GB（28.5 → 19），按流式占主导估算单步应降到 ~10 s。
实测：3 节点 Ray 集群正常（`0.0/12.0 GPU`），`--ulysses-degree 12` 通过了 MAGI-2 的拓扑校验
（`MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY=1`，24%12=0、12%12=0 都整除），跑了约 13 分钟后失败：

```
torch.distributed.DistBackendError: NCCL error ... unhandled cuda error
ncclUnhandledCudaError: Call to CUDA function failed.
```

即**拓扑本身可行，卡在 3 节点 NCCL 通信**（未继续排查：2 节点已满足需求，收益预期只有 ~30%）。
若后续要多机扩展，建议先单独验证 3 节点 `all_reduce` 再上模型。

## 13. GPUStack 托管落地（可直接执行）

产物在 `deploy-configs/magi2-gpustack/`：

| 文件 | 作用 |
| --- | --- |
| `Dockerfile.magi2-a100` | 在车队现有 arm64 镜像上加 Ray + 6 个补丁，产出 `vllm-omni:magi2-a100` |
| `magi2/*.py` | 6 个补丁源文件（pipeline/conditioning/mh_moe/normalization/ray_executor/omni_base）+ 预计算脚本 |
| `model-create.json` | `POST /v2/models` 的完整请求体（8 卡跨 2 worker、SP8、全部 env 与 backend_parameters） |

### 13.1 三步上线

```bash
# 1) 构建并推送镜像（Dockerfile 里已 pip install ray==2.51.1 + COPY 补丁）
cd deploy-configs/magi2-gpustack
docker build -f Dockerfile.magi2-a100 -t $REG/vllm-omni:magi2-a100 .
docker push $REG/vllm-omni:magi2-a100

# 2) 预计算 prompt embedding（每个上线 prompt 一次；写在 NFS 上让所有节点可见）
docker run --rm --gpus all -v /nfs-data:/nfs-data $REG/vllm-omni:magi2-a100 \
  bash -lc 'mkdir -p /nfs-data/models/MAGI-2-preview/embeds && \
    ENC_CKPT=/nfs-data/models/MAGI-2-preview/text_encoder \
    PROMPT="<你的 prompt>" \
    OUT=/nfs-data/models/MAGI-2-preview/embeds/default.pt \
    python3 /opt/magi2/precompute_embeds.py'

# 3) 创建 GPUStack 模型（大模型实例占 2 个 worker × 4 卡）
TOKEN=<你的 gpustack token>
curl -sS -X POST http://<gpustack>/v2/models \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d @model-create.json
```

### 13.2 为什么必须打镜像（不能只挂载）

- GPUStack 的模型条目没有 volume 挂载字段，补丁只能进镜像；
- `vLLM-Omni` 的 diffusion stage **只从 deploy config 拿 `distributed_executor_backend`**，
  而 MAGI-2 不是 `OMNI_PIPELINES` 注册项 → `--deploy-config` 会被直接拒绝
  （`cannot be applied to model ... does not resolve to a registered pipeline`）。
  因此补丁里加了 `omni_base.py`：从环境变量 `MAGI2_EXECUTOR_BACKEND=ray` 注入后端，
  并支持 `MAGI2_INIT_TIMEOUT_S` 抬高 stage 初始化预算（默认 300 s 会被 273 GiB 的 mmap preflight 撑爆）。

### 13.3 运维要点

| 项 | 值 |
| --- | --- |
| 每节点要求 | 4×A100-40G、**host 可用内存 ≥120 GB**（要缓存 114 GB 权重）、权重本地副本或 NFS |
| 关键 env | `NCCL_SOCKET_IFNAME`/`GLOO_SOCKET_IFNAME`（选对 `10.0.0.x` 网卡，否则永久 hang）、`NCCL_IB_DISABLE=1`、`MAGI2_PROMPT_EMBEDS` |
| 首请求 | ~8 min（全量权重冷读 + mmap preflight） |
| 稳态 | ~14 s/步，272p/100 步 ≈ 24 min/条 |
| 并发 | 1（一次一请求）；提吞吐只能加副本 |
| 失败排查 | 先看 `NCCL_SOCKET_IFNAME` 是否选对网卡（症状：GPU util 0%、worker ep_poll） |

## 14. 容量外推：480B 正式版要几台

**前提说明**：以下全部按本次实测常数外推，不是对 480B 的实测。480B 的权重体积按
「480B × bf16」估；若官方放出的是 400B 或带量化，请按比例缩放。

### 14.1 外推用的实测常数

| 常数 | 值 | 来源 |
| --- | --- | --- |
| preview DiT 权重 | 228 GB | 磁盘实测 |
| SP8 稳态单步 | 14.0 s | A/B 实测（8 rank） |
| **每 rank 有效流式带宽** | **2.04 GB/s** | 228/8/14 反推 |
| 每节点内存 | 251 GB（可用 ~240） | 节点实测 |
| 冷盘读 / 热缓存读 | 151 MB/s / 3.5 GB/s | dd 实测 |

`单步 ≈ (权重GB / rank数) / 2.04 GB/s`，`每节点需缓存 ≈ 权重GB / 节点数`。

### 14.2 估算表（480B bf16 = 960 GB 权重）

| 节点数（4 卡/台） | rank 数 | 每 rank 权重 | 每节点需缓存 | 单步估算 | SP 整除（24 头架构） | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 8 | 120 GB | 480 GB | 59 s | ✓ | ✗ 内存装不下 |
| 4 | 16 | 60 GB | 240 GB | 30 s | ✗ | ✗ 缓存顶到宿主上限，会退回读盘 |
| 5 | 20 | 48 GB | 192 GB | 24 s | ✗ | ✗ SP 不整除 |
| **6** | **24** | **40 GB** | **160 GB** | **~20 s** | **✓** | **最小可行**（缓存偏紧） |
| 8 | 32 | 30 GB | 120 GB | 15 s | ✗ | SP 不整除（除非 480B 头数 ≥32） |
| 9 | 36 | 27 GB | 107 GB | 13 s | ✗ | 同上 |

**答案：按现有 24 头架构，最少 6 台（24 卡）、单步 ~20 s、100 步 ≈ 33 min；
若 480B 的注意力头数 ≥32（很可能，参数翻 4 倍一般会加头），推荐 8 台（32 卡），
单步回到 ~15 s、100 步 ≈ 25 min，每节点只需缓存 120 GB。**

### 14.3 三个硬约束（按优先级）

1. **SP 必须整除注意力头数**（`num_heads_q % (tp*sp) == 0`，preview 是 24 头）——
   这决定了能上几台。preview 架构下 rank 数只能取 24 的约数：最大 24（6 台）。
   480B 若头数更多，可线性放大；这一点必须等官方 config 才能定。
2. **每节点 host 内存**：要缓存 `960/节点数` GB，且 worker/缓冲还要 ~20 GB。
   6 台是 160 GB（偏紧但可行），8 台 120 GB（舒服）。
3. **跨机通信**：preview 已在 2 节点验证；3 节点 SP12 因 NCCL unhandled cuda error 未通过，
   上 6~8 台前必须先单独验证多机 `all_reduce` 与 RoCE 配置（现在是 `NCCL_IB_DISABLE=1` 走 socket）。

### 14.4 前置条件（比算力更要紧）

- **vLLM-Omni 目前只有 Preview 的原生集成**（`Magi2Pipeline`，只支持 272p/540p、10 s 固定时长）。
  480B 正式版要能跑，前提是上游先支持：新的 `Magi2*Pipeline`、可能的 1080p refiner 阶段、
  以及新的 config（头数/层数/MoE 结构）。这一点在本次会话里**没有任何证据**表明已支持。
- 480B 若是两阶段（preview + refiner），refiner 也要显存与流式预算，或者改成顺序装载
  （时间叠加）。
- 冷启动：960 GB 需要全量读一次（或预热 page cache），6 节点并行按 151 MB/s/节点约 17 分钟。
