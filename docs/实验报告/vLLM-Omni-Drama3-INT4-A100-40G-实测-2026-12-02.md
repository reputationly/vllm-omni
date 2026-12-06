# vLLM-Omni · Fish Audio Drama 3 (fish_omni) A100-40G 单卡实测

> 平台：鲲鹏920 ARM aarch64 + 4×A100 PCIE 40G（sm_80，无 NVLink）· 测试机 `dev-gpustack-a100-0007`（gpu7，4 卡全空）
> 镜像：`reputationly/vllm-omni:arm64-a100-latest`（image id `cf9e6f8d6237`，vLLM 0.33.0，torch 2.14.0+cu130）
> 权重：`fishaudio/drama-3-int4` ← `/nfs-models/wuhanjisuan894/models/fishaudio/drama-3-int4`（23 GiB / 20 文件 / 62,635 张量，四道校验通过）
> 部署档：`/nfs-models/wuhanjisuan894/deploy-configs/drama3_int4_a100_40g.yaml`（由镜像内 `vllm_omni/deploy/fish_omni.yaml` 收窄而来）
> 参考音色：Seed-TTS-Eval en0，3.90 s / 24 kHz（`ref_text`="We asked over twenty different people, and they all said it was his."）
> harness：`/root/drama3_devtest.sh`（起容器 + 3 s 间隔采样显存/内存 + 等 `/health` + 冒烟）
> 日期：2026-12-02

---

## 0. 结论先行

1. **能跑，但必须换 INT4 权重 + 换部署档。** 上游 recipe 的 FP8 档（`fishaudio/drama-3`，张量 39.59 GB，H200 上实测 stage 0 权重 36.9 GiB）**单张 40G 装不下**；A100 只能走同门发布的 `fishaudio/drama-3-int4`（混合 INT4：专家 GPTQ 4bit group128、7 个 dense 目标走 gptq_marlin，张量 22.10 GB）。
2. **显存占用：峰值 31.8 GiB / 39.5 GiB 可用（约 79%）**，其中权重+非 torch 23.89 GiB、峰值激活 1.0 GiB、CUDA graph 0.11 GiB、KV 2.62 GiB；**主机内存峰值 19.3 GB / 251 GB**。
3. **能同时装下两个阶段**（stage 0 语言主干 + stage 1 DAC 声码器）的关键是重新切 `gpu_memory_utilization`：上游默认 `0.78 / 0.10` 在 40G 上会把 codec 阶段挤到 OOM，实测 `0.70 / 0.12` 才稳。
4. **首段音频可用**：44.1 kHz，正常电平（RMS −20~−25 dBFS，峰值 −2.5~−7.7 dBFS），speaker 标签与 `[sighs]/[laughs]` 位置标签都生效；4 条请求全部 HTTP 200。
5. **速度**：单请求（预热后）RTF 0.22~0.25（4.1~5.9 s 音频用 1.0~1.3 s）；4 并发 4 条请求合计 ~1 s 出 16.76 s 音频（≈16.8× 实时）。上游 H200 单卡 4 并发报 467.6 帧/s，这档在 A100 上量级相同。
6. **冷启动很贵**：`/health` 到就绪 580 s（权重 36 s + stage 0 246 s（含 82.9 s 编译）+ stage 1 134 s）；**第一个请求额外 ~13 s**（codec CUDA graph 与参考音编码预热），第二个请求起才回到 1 s 量级。

---

## 1. 为什么必须换 INT4

`drama-3` 的 dtype 分布（直接读 15 个 shard 的 safetensors header 统计）：

| dtype | 张量数 | 字节 | 占比 |
|---|---|---|---|
| F8_E4M3 | 30,720 | 32.21 GB | 81.4% |
| BF16 | 805 | 7.37 GB | 18.6% |
| F32（block scale） | 30,720 | 0.01 GB | 0.0% |
| 合计 | 62,245 | **39.59 GB** | |

- H200 上这 39.59 GB 摊成 36.9 GiB 常驻；A100 40G 只有 39.49 GiB 可用，**权重本身就把卡占满**，KV/激活/声码器无处可放。
- `fishaudio/drama-3-int4` 把 30,720 个专家张量从 FP8 压到 GPTQ 4bit（`quant_stats.json`：专家 32.22 GB → 16.61 GB，dense 2.56 GB → 0.67 GB，平均相对误差 0.103 / 0.116），落地 22.10 GB；`drama3-int4` 量化方法在 vLLM-Omni 里就是为 A100 写的（dense 走 gptq_marlin）。
- 该仓自带 `shared_expert_verdict.md`：**shared_expert 不能量化**（SwiGLU 双分支误差相乘 + sigmoid 门控进残差，40 层连乘会把模型打成"能加载但出不了音频帧"）。所以只有 7 个 dense 目标被量化，这一点用现成权重即可，不要自己再压。

---

## 2. 部署档：三次尝试才站住

| 档 | stage0 / stage1 `gpu_memory_utilization` | 结果 |
|---|---|---|
| 上游默认（1×H200 用） | 0.78 / 0.10，`max_num_seqs 128`，capture ≤4096 | ✗ **stage 1 OOM**：`Tried to allocate 768.00 MiB`，`GPU 0 ... 637.56 MiB free`，`Process 1207 has 30.65 GiB in use` |
| 只收 stage0 | 0.62 / 0.12，`max_num_seqs 16`，capture ≤16 | ✗ `ValueError: No available memory for the cache blocks`（0.62×39.49=24.5 GiB 减去 21.32 GiB 权重与激活后不够一块 KV） |
| **可用档** | **0.70 / 0.12**，`max_num_seqs 16`，`max_num_batched_tokens 2048`，`max_model_len 4096`，capture `[1,2,4,8,12,16]` | ✓ 就绪，KV 2.62 GiB / 38,229 token |

差分档只改了这些（其余 async_chunk、codec 窗口、采样参数全部沿用上游）：

```yaml
# stage 0
max_num_seqs: 16            # 128 →
gpu_memory_utilization: 0.70 # 0.78 →
max_num_batched_tokens: 2048 # 4096 →
max_model_len: 4096          # 8192 →
compilation_config:
  max_cudagraph_capture_size: 16                      # 4096 →
  cudagraph_capture_sizes: [1, 2, 4, 8, 12, 16]       # 128 档长列表 →
# stage 1（codec）
max_num_seqs: 16
gpu_memory_utilization: 0.12 # 0.10 →
max_num_batched_tokens: 16384
max_model_len: 8192
```

顺带一条 vLLM 自己的建议：启动日志给出 `--kv-cache-memory=14926946304`（13.9 GiB）可以"吃满"这张卡——**还有约 11 GiB 显存没被利用**，若要把 `max_num_seqs` 往上提，这就是余量所在（本报告只验证 16 seqs 档）。

---

## 3. 实测数据

### 3.1 启动（AOT 编译缓存已热）

| 阶段 | 耗时 |
|---|---|
| 权重加载（NFS 读 23 GiB） | 36.16 s（`Loading weights took`） |
| stage 0 `init engine`（profile + KV + warmup） | **246.38 s**（其中 `torch.compile` 82.91 s） |
| stage 1（DAC codec）`init engine` | 133.73 s |
| **容器起到 `/health` 200** | **580 s** |
| 首个请求额外开销 | ~13.4 s（之后同文本请求 1.0~1.3 s） |

⚠️ 默认 `--stage-init-timeout` 是 300 s，**A100 上第一次必然超时被杀**（`did not become ready within 300s`），必须显式 `--init-timeout 2400 --stage-init-timeout 2400`（现网 H3 的启动参数也是这么写的）。

### 3.2 显存 / 内存（3 s 间隔采样，GPU0 单卡）

| 项 | 实测 |
|---|---|
| 权重 + 非 torch 常驻 | **23.89 GiB**（vLLM 自报） |
| 峰值激活 | 1.00 GiB |
| CUDA graph 池 | 0.11 GiB |
| KV cache | 2.62 GiB → 38,229 token，4,096 token/请求时并发上限 9.33× |
| **GPU0 峰值（含 4 并发）** | **32,864 MiB（31.8 GiB）/ 40,960 MiB** |
| GPU1~3 | 全程 4 MiB（未使用，单卡即可） |
| **主机内存峰值** | **19.3 GB / 251 GB**（加载期 mmap 峰值，稳态更低） |
| 模型加载期 GPU 占用 | 22.6 GiB →（profile 后 KV 分配）28 GiB → 32.5 GiB 稳态 |

### 3.3 冒烟（`/v1/audio/speech`，`response_format=wav`）

| 用例 | 文本 | wall | 音频 | RTF |
|---|---|---|---|---|
| en_plain | The quarterly report is due on Thursday… | 1.08 s | 4.27 s @44.1k | **0.25** |
| en_tags | `[sighs] Fine. If we miss it…[laughs] Well…` | 1.33 s | 5.94 s | **0.22** |
| zh | 报告周四要交，请在中午之前完成。 | 1.00 s | 4.13 s | **0.24** |
| multi | `<\|speaker:0\|>…<\|speaker:1\|>…` | 1.12 s | 4.83 s | **0.23** |
| 4 并发 × en_plain | — | ~1 s（总） | 4.46/3.99/4.18/4.13 s | 聚合 ≈16.8× 实时 |

电平检查（numpy 复算）：RMS −20.2~−24.9 dBFS，峰值 −2.5~−7.7 dBFS，静音占比 21~44%（en_tags 44% 与 `[sighs]`/`[laughs]` 的位置标签相符）。产出的 wav 在 `checkpoints/drama3-test-audio/`。

---

## 4. 踩到的接口坑（比显存更容易卡住人）

1. **`ref_audio` 不收裸路径**：只认 `http(s)://`、`data:...`、`file://...`。传 `/out/ref_en0.wav` → `400 ref_audio must be a URL (http/https), base64 data URL (data:...), or file URI (file://...)`。
2. **`file://` 还需要服务端开白名单**：默认报 `500 Cannot load local files without --allowed-local-media-path`。本报告用 **base64 data URL** 绕开（187 KB wav ≈ 250 KB payload），生产建议 `--allowed-local-media-path /path` 更省带宽。
3. **模型卡上 `ref_audio` 走 HF 直连**（`huggingface.co/datasets/...`），在我们的机器上不通；容器里要用本地/魔搭地址或 data URL。
4. stage 1 的 `Loading weights took 8576533.40 seconds` 是日志打印 bug，实际秒级，勿当真。

---

## 5. 复现

```bash
# 1) 权重（24 GB，四道校验：清单 SHA-256 / index 自洽 / config 契约 / codec.pth 归档）
MODEL=drama-3-int4 JOBS=8 bash scripts/download_drama3.sh      # DEST 自动落到 /nfs-models/wuhanjisuan894/models/fishaudio/drama-3-int4

# 2) 起服务（单卡，40G 档）
docker run -d --name drama3test --gpus all --ipc=host --shm-size=32g --network host \
  -v /nfs-models:/nfs-models -v /root/drama3test:/out \
  -e VLLM_USE_MODELSCOPE=0 \
  --entrypoint bash <IMG> -lc "exec vllm serve /nfs-models/wuhanjisuan894/models/fishaudio/drama-3-int4 \
    --omni --port 8091 --host 0.0.0.0 \
    --deploy-config=/nfs-models/wuhanjisuan894/deploy-configs/drama3_int4_a100_40g.yaml \
    --init-timeout 2400 --stage-init-timeout 2400 > /out/serve.log 2>&1"

# 3) 冒烟（参考音频内联成 data URL）
python3 -c "import base64,json;b=base64.b64encode(open('ref_en0.wav','rb').read()).decode();print(json.dumps({'input':'[sighs] Fine. If we miss it, it is on you.','voice':'default','ref_audio':'data:audio/wav;base64,'+b,'ref_text':'We asked over twenty different people, and they all said it was his.','response_format':'wav'}))" > p.json
curl -s -X POST http://127.0.0.1:8091/v1/audio/speech -H 'Content-Type: application/json' --data @p.json -o out.wav
```

---

---

## 6. 双卡（2×A100-40G）适配实测 —— 2026-12-02 06:00 追加

### 6.1 先纠正一个前提：CUDA 上**没有** tensor parallel

`vllm_omni/model_executor/models/fish_omni/fish_omni_model.py` 里 `_reject_unsupported_fish_parallel()`
写死了：

```python
# Packed GDN decode, the replicated tower, and the per-step noise broadcast
# have been run at TP=2 only on NPU. CUDA stays single-rank until then.
if parallel_config.tensor_parallel_size != 1 and current_platform.device_type != "npu":
    raise NotImplementedError("fish_omni tensor parallel is supported on NPU only")
```

也就是说**不能靠 TP2 把权重切到两张 40G 卡上**（NPU 那条路才有 TP2+EP）。两张卡能做的、也是本报告验证的，
是**按阶段拆卡**：stage 0（Qwen3.5 MoE 主干 + codebook tower）独占 GPU0，stage 1（DAC 声码器）独占 GPU1，
并关掉 `cuda_mps`（不再需要在一张卡上共用）。

配置文件：`/nfs-models/wuhanjisuan894/deploy-configs/drama3_int4_a100_40g_dual.yaml`
（stage0 `devices:"0"` + `gpu_memory_utilization 0.90` + `max_num_seqs 64` + capture ≤64；stage1 `devices:"1"` + `0.30`）。

### 6.2 结果：KV 从 2.62 GiB 抬到 10.4 GiB，吞吐翻倍

| 指标 | 单卡档（0.70/0.12） | **双卡档（0.90 + 独占 codec）** |
|---|---|---|
| GPU0 峰值显存 | 32,864 MiB（31.8 GiB） | 36,631 MiB（**35.8 GiB**） |
| GPU1 峰值显存 | — | 8,591 MiB（8.4 GiB） |
| 可用 KV | 2.62 GiB / 38,229 token / 9.33× | **10.4 GiB / 152,007 token / 37.11×** |
| 权重+非 torch | 23.89 GiB | 24.08 GiB（同） |
| 激活 / CUDAGraph | 1.00 / 0.11 GiB | 0.89 / 0.14 GiB |
| 主机 RAM 峰值 | 19.3 GB | 19.8 GB |
| 起到 `/health` | 580 s | **423 s**（两阶段并行初始化，快了 157 s） |
| 单请求 RTF（预热后） | 0.22~0.25 | 0.20~0.26（同量级） |

并发扫描（同一段英文文本，`max_num_seqs 64`）：

| 并发 | 墙钟 | 音频合计 | 吞吐 | 成功率 |
|---|---|---|---|---|
| 8 | 1.91 s | 34.83 s | **18.2× 实时** | 8/8 |
| 16 | 2.54 s | 68.41 s | **26.9× 实时** | 16/16 |
| 32 | 3.60 s | 135.33 s | **37.6× 实时** | 32/32 |

对比单卡档（未扫并发）只有 4 并发 ≈16.8×，双卡档把 KV 抬了 4 倍后 32 并发仍是 200，
说明**40G 单卡的瓶颈是 KV 而不是算力**——把 codec 挪走换来的 8~10 GiB 显存直接变成了并发。

一个观测：`en_tags`（`[sighs] … [laughs] …`）在双卡档出了 10.96 s 音频（单卡档 5.94 s），
同样的文本、同样的采样参数（temperature 1.0）——位置标签带来的停顿长度方差很大，不是配置差异。

### 6.3 FP8（上游 `drama-3`）在两卡上仍然不行

顺手把 FP8 权重也拉到 NFS 并用"极限档"（stage0 `0.97`、`max_num_seqs 8`、capture ≤8、`max_model_len 2048`，
codec 在 GPU1）试了一次：

- vLLM **接受**了 sm_80 上的 FP8：`Using MARLIN Fp8 MoE backend`，
  并警告 `Your GPU does not have native support for FP8 computation … Weight-only FP8 compression will be used`；
- 但加载后即 `39.45 GiB / 39.49 GiB` 用满，在 Inductor autotune 里
  `CUDA out of memory. Tried to allocate 160.00 MiB … 40.56 MiB is free`，引擎初始化失败。

结论：**A100 40G 上 FP8 档不可行**（36.9 GiB 权重 + Marlin 重排/激活余量 ≈ 39.45 GiB，没有 KV 空间）。
要用 FP8 只有三条路：换 ≥80G 的卡、给 `fish_omni` 补 CUDA TP（照 NPU 那条 TP2 路径移植）、或继续用 INT4。

---

## 7. 与现网 Breeze-TTS-2 的性能对比（2026-12-02 07:00 追加）

### 7.1 协议

同一台机器 `dev-gpustack-a100-0007`、同一个镜像 `arm64-a100-latest`、同一天同一批请求：

- 文本：仓库 `benchmarks/build_dataset/seed_tts_smoke/en/meta.lst` 的 30 条英文 prompt（每条 8~15 词）；
- 参考音色：同一条 `en0` 片段（3.90 s / 24 kHz），`ref_text` 固定；
- 请求：`/v1/audio/speech`，`stream=true` + `stream_format=audio` + `response_format=pcm`，
  逐块读响应，`ttfp` = 首块非空音频到达时间，`rtf` = 末块时间 / 音频时长（时长按 `x-audio-sample-rate` 与字节数换算）；
- 每条并发先 2 次预热，再跑 30 条；失败率单独统计（全部 0 失败）；
- 客户端：`/root/bench/bench_ttfp.py`（两边只差请求体：Breeze 传 `task_type=Base`，Drama 传 `voice=default`+`max_new_tokens=500`）。

Breeze 的"现网档"取自在跑的生产 replica 的真实命令行（`docker inspect tts2-6clwl-run-0`）：

```bash
vllm serve /nfs-models/wuhanjisuan894/models/Breeze-TTS-2 --omni \
  --deploy-config /usr/local/lib/python3.12/dist-packages/vllm_omni/deploy/breeze_tts_2_throughput.yaml \
  --allowed-local-media-path /nfs-output --trust-remote-code
```

### 7.2 结果

**Breeze-TTS-2 现网档（1×A100-40G，`breeze_tts_2_throughput.yaml`）**

| 并发 | TTFP p50 | TTFP p95 | RTF 均值 | 吞吐（× 实时） |
|---|---|---|---|---|
| 1 | 418.2 ms | 422.4 ms | 0.295 | 3.40 |
| 4 | 525.0 ms | 2736.5 ms | 0.448 | 8.82 |
| 8 | 634.0 ms | 3090.4 ms | 0.571 | 13.38 |
| 16 | 3433.6 ms | 3541.2 ms | 0.847 | 17.65 |

**Drama 3 INT4 双卡档（2×A100-40G，`drama3_int4_a100_40g_dual.yaml`）**

| 并发 | TTFP p50 | TTFP p95 | RTF 均值 | 吞吐（× 实时） |
|---|---|---|---|---|
| 1 | **282.5 ms** | **295.1 ms** | 0.230 | **4.37** |
| 4 | **309.6 ms** | **738.6 ms** | 0.394 | **9.88** |
| 8 | **534.4 ms** | **851.6 ms** | 0.569 | **13.51** |
| 16 | **1243.0 ms** | **1263.8 ms** | 0.738 | **20.49** |

**Drama 3 INT4 单卡档（1×A100-40G，`drama3_int4_a100_40g.yaml`：0.70/0.12、`max_num_seqs 16`、capture ≤16）—— 2026-12-02 07:20 补测**

| 并发 | TTFP p50 | TTFP p95 | RTF 均值 | 吞吐（× 实时） |
|---|---|---|---|---|
| 1 | 288.3 ms | 291.3 ms | 0.236 | 4.29 |
| 4 | 319.7 ms | 633.6 ms | 0.415 | 9.46 |
| 8 | 549.8 ms | 856.4 ms | 0.592 | 13.03 |
| 16 | 1418.1 ms | 1443.3 ms | 0.777 | 19.18 |

单卡 vs 双卡（同为 INT4）：并发 ≤8 两者在噪声内相同（TTFP 283~288 / 534~550 ms，吞吐 4.29~4.37 / 13.0~13.5×）；
**并发 16 双卡只快 6%（20.49× vs 19.18×），p95 好 12%（1.26 s vs 1.44 s）**。
换句话说：**第二张卡换来的主要是 KV 余量（2.62 → 10.4 GiB）和 64 seqs 的上限，不是当前的吞吐**。

**Breeze-TTS-2 低延迟档（1×A100-40G，镜像默认 `breeze_tts_2.yaml`，`max_num_seqs 2`）——对照组**

| 并发 | TTFP p50 | TTFP p95 | RTF 均值 | 吞吐（× 实时） |
|---|---|---|---|---|
| 1 | **82.1 ms** | 83.8 ms | 0.304 | 3.29 |
| 8 | 4659.3 ms | 5812.9 ms | 1.238 | 5.68 |

### 7.3 怎么读这张表

1. **首段音频延迟：Drama 3 在现网档面前赢，但输给 Breeze 的低延迟档。**
   现网档 conc1 是 418 ms（它把 `initial_codec_chunk_frames` 提到 16 帧换吞吐），Drama 是 283 ms；
   而 Breeze 默认档只要 82 ms。**Drama 的 283 ms 同样是自己档位决定的**（`codec_chunk_ramp` 首窗 6 帧 ≈ 278 ms），
   把首窗砍到 1~2 帧理论上有 ~100 ms 量级，属于可调项，不是模型极限。
2. **并发下的稳定性：Drama 明显更好。** Breeze 现网档在 conc 4/8 的 p95 冲到 2.7~3.1 s（尾延迟排队），
   Drama 同期 p95 是 0.74~0.85 s；conc16 时 Breeze p50 已经 3.4 s，Drama 1.24 s。
3. **吞吐：Drama 小幅领先，而且单卡就够。** conc16 双卡 20.49× vs Breeze 现网档 17.65×；
   **Drama 单卡同档也是 19.18×，仍高于 Breeze 的 17.65×，且 TTFP 全程更低**——单卡对单卡比较时
   Breeze 不再有每卡优势（TTFP conc1 418 vs 288 ms、conc16 3.43 s vs 1.42 s）。
   （Drama 是 35.9B 总参/3B 激活的 MoE，Breeze 是 28 GB 量级的双阶段 AR 模型，本来就不是一个体量。）
4. **显存**：Breeze 现网档 29 GB / 单卡；Breeze 低延迟档 13.4 GB / 单卡；Drama 36.1 + 8.5 GB / 两张卡。
5. **本次没测质量**（WER/SIM/UTMOS）。Drama 的卖点是多说话人（16 个 `<|speaker:N|>`）、长文本分块、
   位置标签（`[sighs]` 等）和 83 语言；Breeze 是演讲/克隆风格 + 声音设计。**只凭这张表不能得出"该换"的结论**，
   要换得先补 Seed-TTS-Eval 的 WER/SIM 对照。
6. 启动成本差异也要算进运维：Breeze 这次冷启动（Triton autotune 全跑）≈12 min，Drama（AOT 缓存热）423 s。

---

## 8. 拓扑选择：两个单卡副本 vs 一个双卡实例（2026-12-02 08:40 追加）

两种都占两张 A100-40G，跑的是同一份 INT4 权重、同一批 30 条 prompt、同一个客户端：

- **A) 2 副本**：每个副本 1 张卡、`drama3_int4_a100_40g.yaml`（0.70/0.12、`max_num_seqs 16`），端口 8091/8094，
  两侧同时打 30 条请求；
- **B) 1 个双卡实例**：`drama3_int4_a100_40g_dual.yaml`（stage0 GPU0 0.90 + codec GPU1 0.30、`max_num_seqs 64`）。

| 目标并发 | A) 2 副本合计 | B) 单实例双卡 |
|---|---|---|
| **32 流**（A 每副本 16） | **33.72× 实时**，TTFP p50 832 ms，RTF 0.914 | 28.66× 实时，TTFP p50 2432 ms，RTF 1.056 |
| **64 流**（A 每副本 32，超 16 seqs 上限） | 31.95× 实时，TTFP p50 ~4.9 s，RTF 1.71 | **44.84× 实时**，TTFP p50 3856 ms，RTF 1.276 |
| 单卡效率（32 / 64 流） | 16.9× / 16.0× 每卡 | 14.3× / 22.4× 每卡 |
| 显存 | 32.5 GiB × 2 张 | 35.8 + 8.4 GiB |
| 起服务 | 两副本并行冷启 ~15 min（CPU 争用），单副本 8 min | 423 s（AOT 热） |

**结论：按目标并发选，没有唯一答案。**

- **≤32 流：2 副本明显更优**——吞吐高 18%，TTFP 好 3 倍（832 ms vs 2432 ms）。原因不是算力，
  而是**批大小**：单实例把 32 条塞进同一个调度批，每步 forward 变长，所有流的首包都被推后；
  两个副本各自只排 16 条，互不干扰。
- **≥64 流：单实例双卡更优**（44.84× vs 31.95×）——两副本在 `max_num_seqs 16` 处饱和，
  32 条/副本只能排队，TTFP 直接到 4.9 s。
- 副本方案还有运维优势：故障域减半、可滚动重启、GPUStack 现成的健康检查与路由就能用；
  代价是每个副本 32.5 GiB 塞不下第二份（单卡 40G 只能一副本）。

**如果要 64 流又要低首包，只能抬副本的 `max_num_seqs`**：单卡 KV 2.62 GiB 只够 9.33 条满长请求，
但我们的 prompt 只有 ~600 行，实际能到 ~30 条；把 `max_num_seqs` 从 16 提到 24/32 需要重测 KV 与 TTFP 的拐点（未测）。

---

## 9. "Mooncake 式共享池"在 Drama 3 上能不能用

结论：**vllm-omni 有 Mooncake 连接器，但它不是"多副本共享 KV 池"，而且 Drama 3 的前缀缓存被显式关掉了，跨实例复用 KV 这条路目前不通。**

1. 仓库里的 Mooncake 是 **OmniConnector（stage 之间）**：`vllm_omni/distributed/omni_connectors/connectors/mooncake_store_connector.py`、
   `mooncake_transfer_engine_connector.py`，用来在 stage 0 → stage 1 跨机搬运中间结果，替代同机的 SharedMemoryConnector。
   它是**流水线内部的传输通道**，不是"所有副本共享一块 KV 池"。
2. vLLM 原生的 `MooncakeConnector`（P/D 分离、跨实例 KV 传输）在 AR 调度器里有识别（`omni_ar_scheduler._uses_native_mooncake_connector`），
   但它服务的是 **prefix cache 命中**；而 Drama 3 的部署档把前缀缓存显式关掉了：

   ```yaml
   # Prompt rows carry ten codes per audio row that token-id prefix hashing
   # does not see.
   enable_prefix_caching: false
   ```

   每行带 10 个 codebook，token-id 前缀哈希看不到这些维度，命中会给出错误的 KV——
   所以**共享池要能用在 Drama 3 上，前提是先给 fish_omni 实现"行 + codebook"感知的 block hash**（上游工作，不是配置项）。
3. 现在真正能"共用"的是**参考音的编码结果**，不是 KV：请求支持 `ref_audio_codes`（`[codebooks, frames]` 原始码）直接传，
   离线路径还支持 `voice_name` 缓存已编码参考音。同一音色反复用时不重复编码参考音，省的是 prefill 时间。
   这跟 Mooncake 的"共享 KV"不是一回事，但对 TTS 的实际收益接近（参考音是唯一的公共前缀）。
4. 想靠"缩小 KV 精度"换并发：omni 的 stage 配置里 `kv_cache_dtype` 只对 diffusion 生效
   （`omni_config._DIFFUSION_SHARED_ONLY_ENGINE_FIELDS`），AR 侧要走 vLLM 引擎参数，且 GDN 的循环状态不受益——
   未验证，收益大概率有限。
5. 当下最稳的"池化"就是 **扩副本 + 路由**（GPUSStack 已经在做），而不是共享 KV。

---

## 10. 单流（并发 1）体验对比 —— 2026-12-02 09:45 追加

单流比的是"人耳朵能感知的东西"，所以这次除了 TTFP/RTF，还量了三项：
**首块音频时长**（播放器一开始有多少缓冲）、**播放欠载**（首块到达即开始播放后，音频秒数落后墙钟秒数的累计量 → 会不会卡顿）、以及**整段完成时间**。

| 档 | TTFP p50 | 首块音频 | RTF | 整段 4.2 s 音频耗时 | 播放欠载（均值） | 有欠载的请求 |
|---|---|---|---|---|---|---|
| Breeze 默认档（低延迟档） | **81 ms** | 80 ms | 0.304 | 1.35 s | **1.8 ms** | 2/20 |
| Drama 单卡档（codec 首窗 6 帧） | 290 ms | 279 ms | **0.240** | **1.00 s** | 11.7 ms | 20/20 |
| Drama 低延迟档（首窗 1 帧） | 252 ms | 46 ms | 0.243 | 1.00 s | **205 ms** | 20/20 |
| Breeze 现网档（throughput profile） | 418 ms | — | 0.295 | 1.37 s | — | — |

### 10.1 Drama 的首包地板 ≈ 250 ms，调首窗没用

把 `codec_chunk_ramp` 首窗从 6 帧（278 ms 音频）砍到 1 帧（46 ms 音频），TTFP 只从 290 → 252 ms，
**并且播放欠载从 11.7 ms 恶化到 205 ms**（播放器只缓冲 46 ms，后续块跟不上节奏）。
原因：这 250 ms 里绝大部分是 **prefill + 第一帧采样 + codec 首解**，不是"等首窗攒够"。

进一步排除参考音编码：同一条 3.9 s 参考 → 252 ms，换成 2.0 s → 248 ms，1.0 s → 241 ms。
**参考音长短只值 ~10 ms**，说明也不是参考音编码瓶颈。

结论：**Drama 的 ~250 ms 是固定开销地板，靠部署档调不下去**，要动只能优化 prefill/首步（prefill 常量化、
CUDA graph 覆盖 prefill、预编码 reference codes 等），那是引擎侧的工作。

### 10.2 谁的单流体验更好

- **首字延迟：Breeze 默认档明显更好**（81 ms vs 250~290 ms，3 倍差距，人能感知）。
  但**现网档反而是 418 ms**——它为了吞吐把首窗提到 16 帧，单流首包比 Drama 还差。
  所以"现网 Breeze vs Drama"这个问法，答案取决于 Breeze 用哪个档。
- **整段完成时间：Drama 更快**（RTF 0.24 vs 0.30，快约 20%）。文本越长差距越明显：
  60 s 音频 Drama ≈14.4 s，Breeze ≈18.2 s。对"一条长配音等结果"的场景，Drama 体感更好。
- **播放连续性：两边都不成问题**（RTF 都远小于 1），Breeze 的欠载更低（1.8 vs 11.7 ms），但都在不可感知量级。
- **质量维度未测**（WER/SIM/UTMOS 都没有），而 Drama 的差异点（16 说话人、位置标签、长文本）恰恰是体验的一部分。

---

## 11. 上游补丁合入 main 与验证（2026-12-02 12:10 追加）

### 11.1 合入了哪三个

按 `#9503 → #10669 → #10556` 的顺序 `git cherry-pick -x` 到 fork `main`（`-x` 打上
`(cherry picked from commit …)` 标记，日后同步上游时用 `git log --grep="cherry picked from commit"` 就能定位并 drop）：

| 本地提交 | 上游 PR | 内容 |
|---|---|---|
| `7acc9c917` | #9503 | `reference_sampling.py`（Fish Audio 参考采样，`hf_overrides.fish_omni_reference_sampling` 开关）+ 每请求 `extra_params.epsilon_cutoff` |
| `f06a47543` | #10669 | 减少静音崩：默认采样 `top_k 30 → -1`、`top_p 0.9 → 1.0`，克隆时用 `fish_omni_reference_top_p: 0.9` |
| `70d1fa63b` | #10556 | 截断可见：非流式 `x-audio-truncated`、SSE `truncated`（Drama 3 / Breeze / Qwen3-TTS / YuE2） |

冲突处理：只有 3 个 AMD buildkite 矩阵文件（`.buildkite/amd/test-amd-ready.yml`、`tests/buildkite/test_amd_*.py`）
和 `tts_adapters/breeze_tts_2.py` 冲突——前者保留我们自己的 CI 版本（上游只是把 fish_omni 测试登记进 AMD 矩阵），
后者两边的字段并存（我们的 `supported_response_formats` + 上游的 `reports_length_truncation = True`）。

### 11.2 验证（gpu7，挂源码覆盖镜像，A100-40G 单卡档，同协议 30 条 prompt）

| 并发 | 打补丁前 TTFP p50 / 吞吐 | 打补丁后 TTFP p50 / 吞吐 |
|---|---|---|
| 1 | 288.3 ms / 4.29× | 298.9 ms / 4.17× |
| 8 | 549.8 ms / 13.03× | 554.2 ms / 13.22× |
| 16 | 1418.1 ms / 19.18× | 1394.7 ms / 20.08× |

**性能在噪声内不变**（16 并发略好）。功能点逐个验过：

- `max_new_tokens=20` 的请求现在回 `x-audio-truncated: true`（以前是静默截断）；
- `extra_params.epsilon_cutoff` 在未开参考采样时回 400：`epsilon_cutoff needs Drama 3 reference sampling: start stage 0 with hf_overrides fish_omni_reference_sampling: true`；
- 新采样默认（`top_k -1` / `top_p 1.0` / `fish_omni_reference_top_p 0.9`）随部署档生效，服务正常起、音频正常出。
- 单元测试没跑成：运行时镜像没装 `pytest_asyncio`（上游测试 fixture 依赖），所以走的是端到端验证。

### 11.3 日后同步上游时要做的

1. 上游把 **DAC 阶段迁到 Model Runner V2** 之后（现在 `fish_omni.yaml` 头部自述 `unavailable with vLLM 0.34 / V2-only execution`）才整包同步；
2. 同步时**同时抬 `build-arm64.yml` 的 `base_image`** 到对应 vLLM 版本（历史三次踩坑都在这里）；
3. 同步完 `git log --grep="cherry picked from commit"` 找到这三个补丁，核对上游语义等价后 drop。

---

## 12. 新镜像回归：GPUStack 纳管的在跑模型逐个冒烟（2026-12-02 17:55 追加）

### 12.1 镜像

`main@e17101aef` 触发 `build-arm64.yml`（workflow run 46845777601，**19.3 分钟成功**）：

- tag：`crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-20261202-drama3-e17101aef`
- ACR manifest digest：`sha256:9d0f9fc12943c8d04bada9dc26c1f38f59241d884658ae4b0de0bd39643c1dd4`
- 基座仍是 `vllm/vllm-openai:v0.33.0@sha256:d825baf9…`（**没抬 0.34**——0.34 移除了 ModelRunner V1，Drama 3 的 DAC 阶段还锁在 V1）

### 12.2 在跑的模型（实测盘点，`prod_models.json` 已过期）

扫 55 台 A100 机的 `docker ps`，GPUStack 实际在跑 **11 个家族 / 51 个副本**；仓库里的 `prod_models.json` 只列了 8 个，
漏了 ace-step、music2、relayvsr、qwen3guard、Zhongsen-Text-8b、shieldgemma2。

### 12.3 vllm-omni 家族：新镜像起独立测试副本 + 真实请求（全过）

每家族在一台空闲机上按现网同样的启动参数起一个测试副本（新 tag），跑一次最小真实请求：

| 家族 | 模型 | 启动 | 请求 | 产物 |
|---|---|---|---|---|
| tts2 | Breeze-TTS-2 | — | http=200，3 s | WAV 24 kHz 单声道 2.88 s |
| minimax-music3 | MiniMax-Music3 | — | http=200，99 s | WAV 32 kHz 立体声 **65.63 s** |
| minimax-h3-fl2va | Pika-H3-Flex-FL2VA-BF16-vLLM | — | http=200，100 s | MP4 H.264 512×288 107 帧 + AAC，4.46 s |
| minimax-h3-ref2va | Pika-H3-Flex-Ref2VA-BF16-vLLM | — | http=200，145 s | MP4 H.264 512×288 107 帧 + AAC，4.46 s |
| minimax-h3-image | MiniMax-H3-Image（TP4） | 142 s | http=200，6 s | PNG **2048×2048**（12.6 MB） |

产物已取回到 `checkpoints/newimage-smoke/`（`tts2.wav`、`h3_fl2va.mp4`、`h3_ref2va.mp4`、`h3_image_2048.png`）。

**请求侧的四个坑**（都在文档里没写清，记下来省时间）：

1. H3 视频 `fps` 固定 24，传别的值直接 400：`output fps is fixed at 24`；
2. 这两个 H3 checkpoint 钉了蒸馏 sigma 表，`num_inference_steps` **只能 6**（或省略），8 会 400；
3. H3-Image 的 `size` 必须落在计费档内：`1024x1024` 被拒（`unsupported_size … outside the billed tiers`），
   `2048x2048`（4.19M px）才行；
4. 请求里的 `model` 必须等于服务端加载的名字（服务端是用路径起的，就写路径；用别名起的写别名，如 `qwen3guard`），否则 404 `Model mismatch`。

### 12.4 其余家族：真实推理/接口冒烟（全过）

这些不跑我们的镜像（镜像更新不影响它们），仍逐个确认活着并能真实出结果：

| 家族 | 探测 | 结果 |
|---|---|---|
| qwen3guard（2 副本） | `/v1/chat/completions` | 200，回 `Safety: Safe\nCategories: None` |
| Zhongsen-Text-8b（6） | `/v1/chat/completions` | 200，正常文本回复 |
| shieldgemma2（8） | `/v1/chat/completions` | 200，回 `No` |
| ace-step（5） | `/v1/chat/completions` | 200，正常出 metadata（BPM/Key/Duration） |
| music2（5） | `/v1/tasks/queue/status` | 200，队列空闲 `queue_available: 12` |
| relayvsr（5） | `/health` | 200（VSR 需要视频输入，未跑真实请求） |

### 12.5 还没做的：切现网

现网 51 个副本**仍然跑旧镜像**（`arm64-a100-latest`，digest `cf9e6f8d6237`）。切新镜像属于发布动作，
按 GPUStack 逐模型滚动（每个模型 3~8 副本），建议顺序：tts2 → minimax-music3 → h3-image → h3-fl2va → h3-ref2va
（先轻后重），每次滚完用上面同一套冒烟确认。

---

## 13. 还没做 / 建议下一步

1. **并发上限**：本档只验到 `max_num_seqs 16`；显存还余 ~11 GiB（vLLM 建议 `--kv-cache-memory=13.9 GiB`），可试 32/64 档看 KV 与 TTFA 曲线。
2. **长文与多角色**：只测到单句；16 个 speaker 标签、长文本自动分块与按块流式没测。
3. **质量基线**：本次只做了功能与电平检查，没有做 Seed-TTS-Eval 的 WER/说话人相似度；A/B 应对照 FP8 版（需要 H200 机器）而不是只跟 INT4 自己比。
4. ~~**FP8 档在 A100 上能否跑**：未实测~~ → 已实测（见 §6.3）：Marlin 权重-only 兜底能加载，但 39.45/39.49 GiB 直接 OOM，**不可行**。
5. 双卡档的并发只扫到 32；KV 152k token 理论上还能到 37 并发，值得往 48/64 推并看 TTFA。
6. 真要吃满双卡算力得给 `fish_omni` 补 CUDA TP（当前 `_reject_unsupported_fish_parallel` 显式拒绝），可照 NPU 的 TP2+EP 路径移植。
