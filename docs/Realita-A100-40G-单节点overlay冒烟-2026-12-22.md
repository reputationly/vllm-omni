# SenseNova-Realita V1.0 单节点 A100-40G overlay 冒烟（2026-12-22）

## 一句话结论

在 **dev-gpustack-a100-0047**（4×A100-PCIE-40GB / 251 GiB RAM）上，用
`PYTHONPATH` + bind-mount 的 overlay 方式（不重建镜像）把上游 PR #12495 的
Realita 离线 RefA2V pipeline 跑通了。官方 `27_refa2v` 前 3 段（243 帧、
10.125 s）在 1344×768 下成功出片：

- 4 卡 TP4 + 文本编码器 TP4，BF16，4 步；
- 生成 333.2 s；**峰值显存 31,125 MiB（30.4 GiB）/卡**；
- 输出 243×1344×768 H.264（24 fps）+ 32 kHz 双声道 AAC（324,000 samples，10.125 s）；
- `/nfs-output/realita_a100_20261222/smoke_3seg_1344x768_defer/27_refa2v_3seg.mp4`。

这还只是**离线**跑通：没有 streaming，没有在线 HTTP 服务，没有注册 GPUStack；
Ref2VA / RefA2VA 也没做（与上游 PR #12495 的支持范围一致）。

## 环境

| 项 | 值 |
| --- | --- |
| 节点 | `dev-gpustack-a100-0047`（内网 10.0.0.149，ssh `gpu47`），4× A100-PCIE-40GB，251 GiB RAM |
| 镜像 | `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-latest`（与仓库 HEAD `c0928a8fc` 的 vllm_omni 逐文件一致） |
| 权重 | `/nfs-models/wuhanjisuan894/models/SenseNova-Realita-V1.0`（官方 BF16，144.05 GB，62 文件，SHA-256 全验过） |
| overlay 代码 | `/nfs-models/wuhanjisuan894/realita_a100/code` → 容器内 `/realita-code:ro`，`PYTHONPATH=/realita-code` |
| 输入素材 | `/nfs-models/wuhanjisuan894/realita_a100/data/27_refa2v_3seg`（官方 `27_refa2v` 的 reference.jpg + 前 3 段 motion prompt + 裁到 255 帧的 audio） |
| 产物 | `/nfs-output/realita_a100_20261222/` |
| 代码分支 | 仓库 worktree `realita-port`（从 `c0928a8fc` 切出） |

## 代码移植（上游 PR #12495 → 本 fork）

以 PR #12495 的 head `7ff13d733` 为底，只取 `vllm_omni/`、测试与
`examples/offline_inference/speech_to_video/speech_to_video.py` 的改动：

- 新增 `vllm_omni/diffusion/models/sensenova_realita/`（inputs / packing / kv_cache /
  streaming / transformer / scheduler / vae / pipeline），并注册 `SenseNovaRealitaPipeline`、
  metadata、model_extras、LoRA capability 等 7 处小改动；
- PR 原来的限制是**单 GPU**（构造时拒绝 TP/SP/CFG > 1）。这里为了 40G×4 节点做了 fork 适配：

  1. **允许 `tensor_parallel_size=4`**（仍拒绝 ulysses/ring/CFG > 1）。
  2. **文本编码器 TP4**：像 fork 的 `MiniMaxH3Pipeline` 一样用
     `init_world_group` 建 4 卡 encoder group，`load_model=rank < text_encoder_tp_size`，
     并保留 encoder 自己从 shard 加载权重的路径（不加 text_encoder 的 `weights_sources`）。
  3. **CPU/GPU 交替驻留**：`text_encoder` 与两个 VAE 构造在 CPU；
     preprocess 时先把 VAE 挪到 CPU，再 `text_encoder.load_to_device()` 做文本编码，
     编码完 `offload_to_cpu()`，再把 VAE 搬回 GPU 做参考图编码。
  4. **延迟 VAE 解码**：denoise 循环里只把每块的 latent rows 存到 list；
     循环结束后把 DiT 搬回 CPU，再把 FP32 video VAE（10.4 GiB/rank）搬上 GPU，
     最后按原顺序喂给 VideoDecoder/AudioDecoder。
  5. **TP 安全的 time embedding / text refiner**：PR 手写的 `F.linear(proj_in.weight...)`
     绕过 TP 的 gather/all-reduce，改成调用 fork 的 `time_embedder`（FP32→BF16）；
     `_refine_text` 改用 fork 的 `model.token_refiner(...)`（H3 TP4 原路径）。
  6. 给 speech_to_video.py 加了 `--text-encoder-tp-size`（Omni 顶层参数，进
     `DiffusionParallelConfig`）。

> 与官方数值对齐还没做：time embedding 是 native FP32 embedder → 转 BF16，官方是
> 直接在 BF16 里算；本轮只验证了「能跑通、形状/音视频流正确、画面不是噪声」。

## 实测

| 用例 | 尺寸 | 段数/帧数 | init | 生成 | 峰值显存/卡 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 27_refa2v 前 3 段 | 384×384 | 3 段 / 243 帧 | 275.5 s | 101.5 s | 35,925 MiB (35.08 GiB) | ✅ |
| 27_refa2v 前 3 段 | 1344×768 | 3 段 / 243 帧 | 126.9 s | 333.2 s | 31,125 MiB (30.4 GiB) | ✅ |

成功用例的输出都校验过：H.264 24 fps、243 帧、10.125 s；audio 32 kHz 双声道、
10.125 s（324,000 samples）。768 用例第 1 帧与第 9 帧 mean abs diff ≈ 5.2/255
（有动作，不是静帧），音频 mean_volume −24.0 dB / max −4.3 dB（非静音）。

### 先踩到、再修掉的 768p OOM

- 初版（VAE 在 denoise 期间留在 GPU）：768×1344 跑 3 段时，在 `_forward_chunk` 的
  clean forward 里 OOM：**40,389 MiB**（总 39.49 GiB / 39.43 GiB 已用，
  尝试再要 54 MiB 失败；PyTorch 已分配 37.81 GiB + 967 MiB reserved）。
- 加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 重试仍然 OOM
  （此时要 36 MiB、只剩 36.5 MiB；allocated 38.50 GiB）。
- 最终解法就是上面的**延迟 VAE 解码**：denoise 期间把 10.4 GiB 的 FP32 video VAE
  留在 host，denoise 完把 DiT 也放回 host，再单独把 VAE 搬上去解码。
  峰值从 39.4+ GiB 降到 30.4 GiB。
- 副作用：一个请求跑完后，4 个 worker 的 RSS 约 44–46 GB/进程（~180 GB 总计），
  因为 text encoder / DiT / VAE 最后都在 host；251 GiB 内存仍装得下，但余量不大。

## 复现

```bash
# 1) 同步 overlay（本地 worktree → devm：/nfs-models/wuhanjisuan894/realita_a100/code）
# 2) 在 gpu47 上
ssh gpu47 'docker run --rm --name realita-smoke --gpus all --ipc host --network host \
  --shm-size 32g \
  -v /nfs-models:/nfs-models:ro -v /nfs-output:/nfs-output \
  -v /nfs-models/wuhanjisuan894/realita_a100/code:/realita-code:ro \
  -e PYTHONPATH=/realita-code -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_LOGGING_LEVEL=INFO -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-latest \
  python3 /realita-code/bench/realita-a100-20261222/run_realita_smoke.py \
    --input-dir /nfs-models/wuhanjisuan894/realita_a100/data/27_refa2v_3seg \
    --output /nfs-output/realita_a100_20261222/smoke_3seg_1344x768_defer \
    --height 1344 --width 768 \
  > /nfs-output/realita_a100_20261222/smoke_3seg_1344x768_defer.log 2>&1'
```

日志与产物：

- `smoke_3seg_1344x768_defer.log`、`smoke_3seg_1344x768_defer.nvidia.csv`
- `smoke_3seg_1344x768_defer/summary.json`、`smoke_3seg_1344x768_defer/27_refa2v_3seg.mp4`
- 失败尝试：`smoke_3seg_1344x768.log`（首次 OOM）、`smoke_3seg_1344x768_expand.log`

## 没做 / 下一步

- 还没有跑官方完整 `27_refa2v`（26 段 / 2147 帧 / 768×1344，按 PR 的 MI325X 数据是 89.5 s
  视频、643 s 生成）；本轮只跑了前 3 段。
- 没有做官方 runtime 输出的逐帧/PSNR 对齐（官方要 FA3，A100 走 SDPA）。
- 没有测同实例第二次请求（本轮每个 container 只发了一次 `generate`）。
- 没有在线服务（`/v1/videos`、streaming）、没有 GPUStack 注册；
  这些在 PR #12495 里本就标注为不支持。
- 没有做量化/剪枝（INT8/W8A8/VDN 等 H3 优化一条都还没套到 Realita 权重上；
  这轮做的是 BF16 TP4 + 逐个组件的 CPU/GPU 驻留策略）。
