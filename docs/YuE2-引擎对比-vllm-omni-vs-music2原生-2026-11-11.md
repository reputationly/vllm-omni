# YuE2 两条引擎的实测对比：vllm-omni 的 `yue2` vs GPUStack 原生 `music2`（YuE2 后端）

2026-11-11，dev 集群 `dev-gpustack-a100-0009`（4×A100-PCIE-40GB，arm64）。

本文只记录**实测到的东西**：同一台机器、同一张卡型号、同一批 prompt、同一份权重，
分别用两套引擎跑一遍，比耗时、内容、资源占用和能力面。所有数字都来自本文记录的命令，
产物在 `/nfs-output/yue2-omni-cmp-20261111/`。

---

## 0. 结论先说

1. **这个仓的 `yue2` 适配是完整的**：模型、`/v1/audio/speech` 适配器、deploy yaml、
   e2e 测试都在镜像里（`/app/vllm-omni/vllm_omni/model_executor/models/yue2`），
   服务能起、能出 48 kHz 立体声整首歌。
2. **默认 deploy（`enforce_eager: true`）比原生慢 4.5–4.7 倍**——78 s 音频要 80 s 才出，
   GPU 利用率只有 21%。**这不是引擎的上限，是配置**：按 recipe 打开 CUDA graphs 后
   降到 17 s，与原生持平（原生 17 s）；4 路并发还略快（29.6 s vs 33.9 s 一波）。
3. **真正的差距在能力面，不在速度**：
   - vllm-omni 服务化**不支持"模型自己规划乐谱"**（`cot=full/melody` 必须调用方给 `abc`，
     否则 400）；离线 example 才有两段式规划。
   - **没有翻唱/扒谱**：仓里只有独立的离线脚本 `tools/sheetsage2_transcribe.py`，要自己串。
   - **没有异步任务面**：OpenAI `/v1/audio/speech` 同步阻塞，没有进度、阶段、取消、排队水位，
     也没有 `.abc`/`.json` 旁挂。
4. **拿它替换 `music2` 目前不划算**：等于用"少三种能力 + 需要自己编排两段式"换
   "OpenAI 兼容 + 可调并发槽位"。若只做「给谱渲染 / cot=off 直出」这一条线，可以用。

---

## 1. 两个引擎各是什么

| | 原生 `music2`（GPUStack 后端 `YuE2`） | 本仓 `yue2`（GPUStack 后端 `vLLMOmni`） |
| --- | --- | --- |
| 代码 | `~/Desktop/code/api/YuE`（上游 YuE2 → YuE2-Turbo → harness） | 本仓 `vllm_omni/model_executor/models/yue2/` |
| 镜像 | `reputationly/yue2:arm64-a100-latest`（2026-09-24，**叠在 vllm-omni 镜像上**） | `reputationly/vllm-omni:arm64-a100-latest`（2026-11-03，vLLM 0.31.0 / torch 2.13） |
| 权重 | `/nfs-models/YuE2/{YuE2-3B, YuE2-Vae, SheetSage2, MERT-v2-FullSong}` | 同一个 `YuE2-3B` + `YuE2-Vae` |
| AR 执行 | Turbo 把 MoT 的 AR 剥成标准 Qwen3 喂 vLLM 0.29（**独立子进程**），MoT+VAE 常驻 | 模型整体在 vLLM 里，AR 走本仓 sampler（phase 掩码 + 窗口惩罚），NAR/VAE 走侧流 |
| 对外 | 异步任务 API `/v1/tasks/music/` | OpenAI `/v1/audio/speech` |

注意两者**共用同一个基座镜像**（torch 2.13 / vLLM 0.29 或 0.31），所以下面的差异不是
框架版本带来的。

GPUStack 现状（`psql` 查 `model_instances`）：模型 `music2`（backend `YuE2`，本地路径
`/nfs-models/YuE2`）**当前 0 副本，route `UNAVAILABLE`**；`vLLMOmni` 后端下**没有任何 yue2
实例**（只有 minimax-music3 / indextts 等）。也就是说这次是现拉起来比，不是比"线上两套服务"。

---

## 2. 启动与部署（vllm-omni 有两个坑）

| | 原生 `music2` | vllm-omni `yue2` |
| --- | --- | --- |
| 冷启动到 `/ready` | **7 分 12 秒**（22:36:05 → 22:43:17，模型目录只读 → 每次重剥 AR 权重 + 重编译） | **2 分 29 秒**（22:43:04 → 22:45:33） |
| 热启动到 `/ready` | **2 分 26 秒**（模型目录可写、复用 `yue2-ar/` 与 `vllm-cache/`） | 2 分 29 秒；开启 CUDA graphs 后 **3 分 31 秒**（多出图捕获） |
| 首次能否直接起 | ✅ | ❌ 前两次启动直接崩 |

vllm-omni 起不来的原因（都在 `vllm_omni/deploy/yue2.yaml` 里写死，离线集群必踩）：

1. `tokenizer: gpt2`——`skip_tokenizer_init: true` 也躲不过
   `vllm/engine/arg_utils.py::get_model_path` 的 hub 解析，离线环境报
   `LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder`。
   解法：预置 `gpt2` 到 HF 缓存，或把该行改成模型目录（本次改成
   `/nfs-models/YuE2/YuE2-3B`，见 `yue2-offline.yaml`）。
2. VAE 默认取 hub id `m-a-p/YuE2-Vae`，同样离线失败。必须给
   `YUE2_VAE=/nfs-models/YuE2/YuE2-Vae`。

原生引擎这两件事由 `pipeline.json` + 模型目录布局自己解决（`/ready` 里还带
`{"cover": true}` 表示 SheetSage2/MERT 已加载）。

本次启动命令（两台服务同机、各占一张 A100）：

```bash
# 原生
docker run -d --name cmp-yue2-native --gpus '"device=0"' \
  -v /nfs-models:/nfs-models:ro -v /nfs-output:/nfs-output \
  -e YUE2_MODEL_DIR=/nfs-models/YuE2 -e YUE2_WARMUP=1 -e YUE2_AR_CONCURRENCY=4 \
  -p 8100:8000 -e YUE2_DATA_DIR=/tmp/yue2-jobs \
  crpi-.../yue2:arm64-a100-latest

# vllm-omni（默认配置）
docker run -d --name cmp-yue2-omni --gpus '"device=1"' \
  -v /nfs-models:/nfs-models:ro -v /nfs-output:/nfs-output \
  -e YUE2_VAE=/nfs-models/YuE2/YuE2-Vae -e HF_HUB_OFFLINE=1 \
  crpi-.../vllm-omni:arm64-a100-latest \
  vllm serve /nfs-models/YuE2/YuE2-3B --omni \
    --deploy-config .../yue2-offline.yaml --tokenizer /nfs-models/YuE2/YuE2-3B \
    --host 0.0.0.0 --port 8101

# vllm-omni（开 CUDA graphs，对应 recipe 里 H200 那套参数）
  ... --stage-overrides '{"0":{"max_num_seqs":32,"gpu_memory_utilization":0.5,
      "enforce_eager":false,"compilation_config":{"cudagraph_mode":"FULL_AND_PIECEWISE"}}}'
```

---

## 3. 耗时

3 条 prompt（`examples/benchmark-requests.jsonl` 那三条：mandarin-pop / english-rock /
english-jazz，seed 42/43/44），**同一份谱、同一个 seed** 交给两个引擎渲染，
同时给出原生"自己规划乐谱"的完整链路。所有请求串行、无其它负载。

### 3.1 单请求

| 引擎 / 模式 | 音频时长 | 端到端 wall | RTF |
| --- | --- | --- | --- |
| 原生 `cot=full`（**含规划乐谱**） | 70.4 / 78.2 / 77.4 s | 21.71 / 21.70 / 22.71 s | 0.31 / 0.28 / 0.29 |
| 原生 `cot=full` + 交回同一份谱（不规划） | 同左 | 15.65 / 17.41 / 17.41 s | 0.22 / 0.22 / 0.23 |
| 原生 `cot=off`（走原版 torch 回退路径） | 43.1 / 84.9 / 73.0 s | 17.18 / 28.77 / 24.99 s | 0.40 / 0.34 / 0.37 |
| **vllm-omni 默认（eager）+ 同谱** | 68.4 / 78.2 / 77.4 s | **72.23 / 82.05 / 80.49 s** | **1.06 / 1.05 / 1.04** |
| **vllm-omni 开图 + 同谱** | 71.3 / 78.5 / 77.9 s | **22.32 / 17.19 / 17.10 s** | **0.31 / 0.22 / 0.22** |
| vllm-omni 默认（eager）`cot=off` | 34.6 / 118.9 / 79.9 s | 42.78 / 124.67 / 83.07 s | 1.24 / 1.05 / 1.04 |

原生侧的分段（引擎自报，`<stem>.json` 的 `timing`）：

| prompt | abc（规划） | semantic（AR） | NAR（flow） | VAE | 引擎内 e2e |
| --- | --- | --- | --- | --- | --- |
| mandarin-pop | 3.10 s / 600 tok | 8.57 s / 1760 tok（205 tok/s） | 4.23 s | 1.01 s | 16.97 s |
| english-rock | 4.48 s / 882 tok | 9.59 s / 1956 tok | 4.51 s | 0.89 s | 19.54 s |
| english-jazz | 5.43 s / 1084 tok | 9.53 s / 1934 tok | 4.52 s | 0.87 s | 20.42 s |

**关键结论**：默认 yaml 的 `enforce_eager: true` 是这道 4.5–4.7 倍差距的全部来源。
打开 CUDA graphs（`FULL_AND_PIECEWISE`，即 recipe 里 H200 的那套）后，
vllm-omni 单请求与原生**打平**（17 s 级），第一条 22.3 s 是图捕获/预热。

### 3.2 4 路并发（同一批 4 首、同一批谱）

| 引擎 | 一波 wall | 产出音频 | 系统 RTF | 单首时延 |
| --- | --- | --- | --- | --- |
| 原生（AR 4 路 + NAR 2 批 + 流水线重叠） | **33.89 s** | 296.4 s | 0.114 | 23.0 / 24.0 / 33.4 / 33.9 s |
| vllm-omni 默认（eager，4 slots） | 89.21 s | 301.0 s | 0.296 | 75.1 / 88.9 / 85.1 / 78.5 s |
| vllm-omni 开图（32 slots 配置） | **29.60 s** | 296.3 s | 0.100 | 17.0 / 25.0 / 29.2 / 20.8 s |

开图后并发吞吐略优于原生（29.6 s vs 33.9 s 一波，系统 RTF 0.100 vs 0.114）。
eager 模式下 4 路也不是没有收益（单首 ~78 s → 一波 89 s，约 3.5 倍），但基数太大。

两处说明：开图那组虽然把 `max_num_seqs` 配到 32，但同时在飞的只有 4 个请求，
槽位数对上面这组数字没有影响；它和默认组的差别是 `enforce_eager=false` +
`gpu_memory_utilization` 0.7→0.5（后者只改变 KV 预留，4 个请求用不满）。

---

## 4. 资源占用

`nvidia-smi` 逐秒采样，按每张卡的活动窗口统计（两个引擎各占一整张 A100-40GB）：

| | 常驻显存 | 峰值显存 | 3 首串行 GPU 利用率 | 4 路并发 GPU 利用率 | 平均功耗 |
| --- | --- | --- | --- | --- | --- |
| 原生 `music2` | 22.5 GiB | **26.8 GiB** | **81.9 %** | **93.2 %** | 180 / 215 W |
| vllm-omni 默认（eager） | 28.0 GiB | **35.2 GiB** | 21.2 % | 34.4 % | 56 / 83 W |
| vllm-omni 开图 | 21.1 GiB | 27.3 GiB | 64.3 % | 84.8 % | 154 / 201 W |

- 常驻差异来自 `gpu_memory_utilization`：yaml 默认 **0.70**（40 GB 卡 → 28 GB KV），
  开图那组用 0.5 → 21 GB。峰值 35.2 GiB 在 40 GB 卡上只剩 ~5 GB 余量，
  长歌词（9000 帧）+ 4 slots 时风险偏高。
- eager 模式 GPU 利用率只有 21 %——不是卡在算，是卡在逐 token 的 Python 采样与
  无图调度上，功耗只有 56 W。这条指标最能解释为什么慢。
- 开图后显存、利用率、功耗都回到与原生同一水平。

---

## 5. 生成内容

同一份乐谱 + 同一个 seed，两边都是 48 kHz 立体声整首歌：

| prompt | 原生时长 / LUFS | omni 开图时长 / LUFS | omni eager 时长 / LUFS | 和声一致性（chroma 相关，vs 原生） |
| --- | --- | --- | --- | --- |
| mandarin-pop | 70.4 s / −14.8 | 71.3 s / −16.8 | 68.4 s / −19.0 | 0.88（开图）/ 0.91（eager） |
| english-rock | 78.2 s / −14.2 | 78.5 s / −13.4 | 78.2 s / −13.9 | 0.86 / 0.90 |
| english-jazz | 77.4 s / −15.2 | 77.9 s / −14.6 | 77.4 s / −16.4 | 0.89 / 0.70 |

- **结构一致**：给了谱以后两边时长差 ≤ 3 s，说明谱对结构的约束被同样执行。
- **和声一致**：逐秒 12 维 chroma 相关 0.86~0.91（作为对照，两条**不同的歌**
  在 cot=off 下相关只有 0.17），说明 omni 确实按同一份谱把和声唱对了，不是另起一首。
- **响度相当**：都是 −13 ~ −19 LUFS 的商业化响度区间，omni 的 wav 是未压缩 PCM，
  原生是 320 kbps MP3。
- **cot=off（不谱曲）两边不可比**：都是模型自由发挥，omni 时长波动大
  （34.6 s ~ 118.9 s），原生也短（43 s ~ 85 s）。要对比必须锁定乐谱。
- **可复现性**：原生同一份谱 + 同 seed **字节级可复现**（"自规划"与"交回同一份谱"两次
  产物 md5 相同：`c2fb82…` / `bd2a0f…` / `af7fbc…`）。vllm-omni 不保证——vLLM 拼批、
  分块预填、浮点累加顺序都会变，同 seed 重跑可能不同曲（这是它的已知取舍）。
- **产物形态**：原生一次任务产出 `音频 + <stem>.abc + <stem>.json`（seed、cot、
  谱来源、backend、token 数、分段耗时、权重 sha256）；vllm-omni 只回音频流，
  谱与统计要调用方自己保存。
- **未做主观听测**：以上都是客观指标（时长、响度、chroma）。音色/唱功/编曲好坏
  需要人耳盲听，本文不给结论。

同一份谱（mandarin-pop / english-jazz）的 A/B 频谱图：
`docs/assets/yue2-compare/spectrogram-native-vs-omni.png` —— 段落边界、节奏密度与
高频纹理对得上，差异在音色细节，不在结构。

---

## 6. 能力面

| 能力 | 原生 `music2`（YuE2 后端） | vllm-omni `yue2` |
| --- | --- | --- |
| 接口形态 | 异步任务：`POST /v1/tasks/music/`、`GET /{id}/status`、`/result`、`DELETE`、`/queue/status` | OpenAI `POST /v1/audio/speech`，同步阻塞到整首歌返回 |
| 文生音乐（模型自规划乐谱） | ✅ `cot=full/melody`，规划 3–5 s | ❌ **服务化明确 400**：`cot=full requires extra_params.abc… not served in v1`；只有离线 example 支持 |
| 给谱 / 改谱重渲染 | ✅ 请求带 `abc` | ✅ `extra_params.abc`（需 `cot=melody/full`） |
| 不谱曲直出 | ✅ `cot=off`（走原版 torch 路径） | ✅ `cot=off`（走本引擎） |
| 翻唱（录音→扒谱→重唱） | ✅ 进程内 SheetSage2，一个任务完成 | ❌ 无（仅离线脚本 `tools/sheetsage2_transcribe.py`，需自己串联两次） |
| 歌词预算拦截 | ✅ 提交时按 600 CJK 单位拦（对应 ~6 min 上限） | ❌ 无（只在 prompt+帧预算超 24576 上下文时报错） |
| 截断策略 | 任一阶段截断 → 任务 `failed`，不出音频 | 产出音频 + 响应头 `audio-truncated: true` |
| 进度 / 阶段 | ✅ `phase` + 单调 `progress` | ❌ |
| 取消 | ✅ DELETE，约 1 s 真中断 | 依赖客户端断连 |
| 采样控制 | `seed`、`cfg_scale`（≠1 走原版路径） | `seed`；`temperature/top_p/top_k/repetition_penalty` 一律拒绝 |
| 并发槽 | 固定 AR 4 路 + NAR 2 批（同一部署服务全部请求） | `max_num_seqs` 可配（yaml 4；开图那组用到 32） |
| 输出格式 | mp3 320k CBR / wav / flac（24-bit） | wav / pcm / flac / mp3 / opus，可覆盖 `sample_rate` |
| 流式 | ❌ 整首交付 | ❌ 明确拒绝 `stream=true` |
| 语言 / 音色字段 | 由 prompt 决定，无独立字段 | 同；`language`、`voice` 字段被拒绝 |
| 乐谱旁挂 | ✅ `.abc` + `.json` | ❌（要自己落盘） |

---

## 7. 为什么默认慢 4.5–4.7 倍

同一张卡、同一个权重、同一份谱，差距只可能来自执行形态：

1. **`enforce_eager: true`**：AR 每步都走 eager，没有图，逐 token 调度开销吃掉全部
   GPU 利用率（21 %）。原生把 AR 剥成标准 Qwen3 交给 vLLM 并用图，4 路还能拼批。
2. **模型自有采样器**：YuE2 的 phase 掩码 + 窗口重复惩罚在 runner 里逐 token 做，
   不像 vLLM 原生 sampler 那样批量化；eager 下这条是主要成本。
3. **NAR/VAE 侧流与 AR 的重叠**：omni 已经把合成放到高优先级侧流（recipe 里的
   async 单阶段），所以开图后两边就平了——说明流水线设计没问题，缺的就是图。

开图后仍存在的差别只有：单请求首条略慢（图捕获），以及并发时 omni 略优
（槽位可以配到 32，原生固定 4）。

---

## 8. 建议

**要替换 `music2`（面向 C 端出歌）——不建议**，缺的是三件产品能力：

- 模型自规划乐谱（`cot=full` 的第一段）在服务化里没有，等于把 YuE2 的卖点砍了一半；
- 翻唱/扒谱没有一体化链路，SheetSage2 只是离线脚本；
- 异步任务面（进度、取消、排队水位、截断即失败、乐谱旁挂）全都要重新在门面上补。

**可以用 vllm-omni 的场景**：

- 「给谱渲染 / 改谱重渲染」这条线：开图后单首 17 s、4 路一波 29.6 s，与原生持平，
  而且接口是 OpenAI 兼容的同步 HTTP，接起来简单；
- 需要把 AR 并发槽位开到 4 以上（原生固定 4）、或需要多格式输出/采样率覆盖时。

**若要推进接入 GPUStack，需要先做四件事**：

1. 修 `vllm_omni/deploy/yue2.yaml`：`tokenizer` 改成模型目录（或镜像内预置 `gpt2`），
   否则离线集群起不来；
2. 部署时注入 `YUE2_VAE`；
3. 把默认配置从 `enforce_eager: true` 改成开图（`FULL_AND_PIECEWISE`），
   并把 `gpu_memory_utilization` 压到 0.5 左右（40 GB 卡上峰值 27.3 GiB，留余量）；
4. 在门面上补两段式编排（先 abc 再 semantic）与乐谱旁挂，才能对等原生能力。

**未验证 / 下一步**：

- **离线两段式（规划 + 合成）在这个镜像上跑不起来**，所以"vllm-omni 自己规划乐谱"的
  端到端耗时没有实测数据。两次尝试（`examples/offline_inference/yue2/end2end.py` 的等价
  driver，GPU2 独占、40 GB 空闲、CUDA 自检通过）都卡在 stage engine 启动：
  日志停在 `[stage_utils.py] Stage 0 logical-to-physical device mapping: 0->0`，
  之后不再输出（`Loading YuE2 VAE decoder` 那行都没到），容器 CPU 0.17%、GPU 2 只用 4 MiB；
  另一次以 `RuntimeError: Engine core initialization failed. Failed core proc(s): {}` 结束。
  同镜像、同权重、同样的 `vllm serve --omni` 路径却能正常起，所以问题在离线 `Omni()`
  这条入口，需要单独排障——**这也意味着现在"规划乐谱"这条能力在服务化里是够不到的**
  （400 的报错文案指向离线 example，而它本轮没能跑通）。
- 每档只跑了 1 轮（3 首 + 4 路一波），没有做重复测量与方差；百分位延迟需要多轮才有意义。
- 主观音质未做盲听。

---

## 9. 复现

产物与脚本：`/nfs-output/yue2-omni-cmp-20261111/`（`native/`、`native-abc/`、`native-off/`、
`omni-off/`、`omni-full/`、`omni-graphs/`、`conc/`、`conc-graphs/`、`gpu_sample.csv`），
客户端在 worker 的 `/root/y2cmp/{bench_native,bench_omni,bench_conc,bench_native_abc}.py`。

```bash
ssh devm 'ssh root@10.0.0.227'          # 机器：dev-gpustack-a100-0009
python3 /root/y2cmp/bench_native.py  <outdir> /root/y2cmp/requests.jsonl full
BASE=http://127.0.0.1:8101 python3 /root/y2cmp/bench_omni.py <outdir> /root/y2cmp/requests.jsonl full <abcdir>
BASE=http://127.0.0.1:8101 python3 /root/y2cmp/bench_conc.py omni <outdir> /root/y2cmp/requests.jsonl full 4 <abcdir>
```

本轮所有测试容器（`cmp-yue2-native` / `cmp-yue2-omni` / `cmp-yue2-omni-g`）已全部停止，
4 张 A100 显存已归零，机器上只剩 `gpustack-worker`；产物与采样数据留在 `/nfs-output` 下。

---

## 附录 A：GPUStack 上 `music2` 的配置体检（2026-11-13 复核）

模型行 `models.id=61`，`updated_at=2026-09-30`：

| 字段 | 现值 | 判断 |
| --- | --- | --- |
| `replicas` | **0** | ❌ 没有任何副本在跑，route target 因此是 `UNAVAILABLE` |
| `gpu_selector.gpus_per_replica` | **4**（`gpu_ids` 4 个） | ⚠️ 与引擎不符；调度器对 `backend=YuE2` 走 `YuE2ResourceFitSelector`，**强制 1 卡/副本**（`_resolve_gpus_per_replica` 直接 return 1），所以这个 4 不会真吃 4 张卡，但会误导人、且是 `4 张卡 ÷ 1 副本` 自动算出来的历史值 |
| `gpu_selector.gpu_ids` | `0015:cuda:0/1`、`0016:cuda:0/1` | ❌ 硬钉 4 张卡，其中 3 张已被别的模型占（ace-step、relayvsr），整卡规则（free ≥ 90% 才算整卡）下只剩 `0015:cuda:0` 可用 → 最多 1 副本，一台机器抖动就归零 |
| `placement_strategy` | `SPREAD` | 与硬钉 `gpu_ids` 冲突（钉卡后 SPREAD 不生效） |
| `env` | `{}` | ⚠️ 全走引擎默认（为 32 GB 5090 调的）；A100-40G 实测 idle 22.5 GiB / peak 26.8 GiB，还有 ~13 GiB 没用上 |
| `backend` / `local_path` / `backend_version` | `YuE2` / `/nfs-models/YuE2` / `1.0.0` | ✅ 正确 |
| `backend_parameters` | `[]` | ✅ 正确（该引擎没有 CLI，开关全走 env） |
| `cpu_offloading` / `distributed_inference_across_workers` | 空 / `f` | ✅ 正确（引擎没有多卡路径） |
| `extended_kv_cache` / `speculative_config` | 关闭 | ✅ 正确（引擎不支持） |
| `restart_on_error` / `access_policy` / `categories` | `t` / `AUTHED` / `["music"]` | ✅ 正确 |

补充两条：

- `/nfs-models` 在 GPUStack 里是 **rw** 挂载（实测 `minimax-music3-*` 容器 `RW=true`），
  所以 `yue2-ar/`、`vllm-cache/` 会被复用，热启 ~2.5 min——现有挂载方式没问题
  （上一轮 7 min 的冷启是我手动挂 ro 造成的）。
- `categories` 含 `music` 时，GPUStack 会跳过推理级健康检查
  （`_get_inference_endpoint_and_payload` 把 MUSIC 列在 skip 集合里），只靠容器 + `/ready` 探活；
  卡死型故障需要在门面/网关侧重试兜底。

建议改成：

```jsonc
{
  "backend": "YuE2",
  "local_path": "/nfs-models/YuE2",
  "replicas": 4,                          // 一台 4 卡机 = 4 副本；要冗余先起 2
  "gpu_selector": { "gpus_per_replica": 1 },   // 不钉具体卡，交给 SPREAD
  "env": {
    "YUE2_VLLM_GPU_MEMORY_UTILIZATION": "0.30",
    "YUE2_MEMORY_BUDGET_GIB": "28",
    "YUE2_AR_CONCURRENCY": "4",
    "YUE2_NAR_BATCH_SIZE": "2",
    "YUE2_MAX_QUEUE": "12",
    "YUE2_WARMUP": "1"
  }
}
```

容量口径（按本文实测换算）：1 副本 ≈ 8.7× 实时（4 路一波 33.9 s 出 296 s 音频），
4 副本 ≈ 35× 实时。门面准入按"1 副本 = 4 个并发槽"配（对应 `lightx2v_model_latency_seconds≈15`、
`lightx2v_model_queue_wait_seconds≈240`）。

可选加压（需先用 9000 帧长歌词压测确认不 OOM）：A100-40G 上把 `0.30 → 0.40`、
`28 → 34`，或把 `YUE2_AR_CONCURRENCY` 提到 6；当前默认值在 4 路实测峰值 26.8 GiB，
还有余量但没验证过长歌。
