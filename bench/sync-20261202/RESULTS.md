# 上游同步 2026-12-02 · dev 环境 A/B 结果（进行中）

镜像：
- BASE  `vllm-omni@sha256:cf9e6f8d…`（现网，2026-11-23，基座 vLLM 0.33.0）
- NEW   `vllm-omni@sha256:44caf2a4…`（本轮，基座 vLLM 0.34.0）

机器：gpu40 / gpu41（dev 集群中仅跑 gpustack-worker、四卡全空的节点）。
所有跑法用 `bench/prod-baseline-20261114/canary/` 的 canary 脚本，
命令 / env / deploy-config 逐字复现现网（见 docs/现网基线配置-2026-12-02.md）。

## 结论（当前）

| 模型 | Δ耗时（热态） | Δ显存（4卡合计） | 判定 |
| --- | --- | --- | --- |
| minimax-h3-image (2k t2i) | −0.6% / −1.5% | +400 MiB | ✅ 通过（显存接近上限） |
| minimax-music3 | −0.28% | −298 MiB | ✅ 通过 |
| minimax-h3-fl2va | 中位 +3.8%，尾部 −0.1% | **+3128 MiB** | ⚠️ 显存超门限 |
| minimax-h3-ref2va | **−2.6% ~ −3.5%（更快）** | **+3200~3400 MiB** | ⚠️ 显存超门限 |
| tts2 (Breeze-TTS-2) | 基线 3.686/0.900 s（2 卡） | 42410 MiB | ⏳ 新镜像臂待跑 |

门限：耗时 ≤ +5%，显存 ≤ +0.5 GiB(512 MiB)。

## ref2va 的干净对拍（两个已预热容器，同一请求，背靠背）

| | 基线 | 新镜像 |
| --- | --- | --- |
| run2 | 84.626 s / 80444 MiB | 82.531 s / 84016 MiB |
| run3 | 85.405 s / 80204 MiB | 82.395 s / 83644 MiB |

- 耗时：新镜像 **快 2.6%–3.5%**；
- 显存：新镜像 **+3.2~3.4 GiB**（约 +0.85 GiB/卡，四卡均匀）。

两次独立测量（canary 全流程 3 次 + 背靠背 3 次）都复现同一量级，不是噪声。
早前记的「+15.7 GiB」是含冷态的异常值，已作废。

## 已知的可疑点（待定位）

两臂启动后驻留显存完全相同（10.76 GiB/卡），卸载模式日志也相同
（`model-level CPU offload enabled for selected components: legacy full`），
差异只出现在请求期，四卡均匀各 +0.85 GiB。

首要嫌疑：本仓合并时让「单块路径」优先走上游的 `fc1_swiglu` 融合核
（`minimax_h3_blocks.py::_fuse_fc1_swiglu`），它的瞬时缓冲比原来的
`fc1 → act_fn` 两段式更大；我方行分块（`VLLM_OMNI_H3_FFN_CHUNKS`）默认 1，两臂都未分块。
**下一步**：把 NEW 臂加上 `VLLM_OMNI_H3_FFN_CHUNKS=2` 复测，若峰值回落到基线量级即确诊。

## 本轮修掉的阻塞问题

1. **出包依赖冲突**：上游 v0.34 runtime 锁把 scipy 压到 1.13.1、soxr 压到 0.5.0.post1，
   而 librosa 1.0.1（diffusers/transformers/funasr 传递依赖）要求 scipy≥1.15、soxr≥1.0。
   实测现网跑的是 scipy 1.18.1 / soxr 1.1.0 → 提回现网版本（`042a69cb6`）。
2. **视频全链路失败**：`_unpack_video_generation_result` 按 4/5 元组解包，
   而上游把返回值换成了 `EncodedVideoResult` 数据类 → 每个视频请求白跑一整趟 GPU 后失败。
   改为两种形态都接受 + 两条回归测试（`32b3a68e7`）。

## 优先项 A1 / A7

### A1（Drama 3 slot-1 `v1` → `v2`）：**通过**

新镜像用 `deploy-configs/drama3_int4_a100_40g.yaml`（我改过的 v2 版）+ 现网权重
`/nfs-models/wuhanjisuan894/models/fishaudio/drama-3-int4` 启动：

- `/health` = **200**，日志 `Application startup complete`，**没有**出现
  `Model Runner V1 is not supported with vLLM 0.34`；
- 私有 MPS 正常拉起（`Started private MPS for GPU-…`）；
- `/v1/audio/speech` 三次：冷态 141.1 s（含 torch.compile），热态 **3.19 / 3.20 s**，
  均 200、438316 字节 wav。

两个必记的坑：
1. **不显式传 `--init-timeout 2400 --stage-init-timeout 2400` 必然启动失败**
   （默认 300 s 门限），与 `docs/实验报告/vLLM-Omni-Drama3-INT4-A100-40G-实测-2026-12-02.md:83`
   记的一致——我第一次就踩了。
2. 冷态那次输出 331820 字节、热态两次 438316 字节，**同一请求体输出长度不同**
   （请求未带 seed）。做逐位对比前必须先固定 seed，否则 md5 无意义。

基线侧（旧镜像 + 其镜像内自带的 v1 档）尚未跑，下次补，用于给出 v1→v2 的耗时/显存 Δ。

### A7（H3 VDN 双实现启动）：**无法用现有制品验证，且不是合并回归**

用配置注释里写明的命令启动 `minimax_h3_singularity_vdn8_ref2va_a100_40g.yaml`
（权重 `MiniMax-H3-Singularity-VDN-INT8-ref2va` + `--lora-path …/stage-dmd-step-250-curve-fl2va-baked2`）：

```
VDNCheckpointError: …/stage-dmd-step-250-curve-fl2va-baked2 carries no adapters/
and …/MiniMax-H3-Singularity-VDN-INT8-ref2va is not a bake
  at vdn.py:758 check_bake_agreement ← resolve_vdn_checkpoint
```

**旧镜像跑同一条命令报完全相同的错**，所以这是"制品/路径与该校验不符"的既有问题，
不是本轮合并引入的。要验 A7 需要先拿到一个真正的 bake 制品（或带 `adapters/` 的
lora 目录），这一点需要制品负责人确认用哪一个。

A7 里真正与合并相关的那半（`vdn_window` 守卫收窄到上游 `VDNH3HybridAttention`、
以及 `VDNCheckpoint` 命名隔离）目前只能靠**代码与静态审计**背书：
`vdnh3.py::from_od_config` 的早退在位、`LocalVDNCheckpoint` / 上游 `VDNCheckpoint`
两套类名与 `self._vdn_local` / `self._vdn` 属性隔离都在（见进度文档 §5.3）。

## tts2（Breeze-TTS-2，2 卡覆盖跑法）

现网档两 stage 都写 `devices: "0"`，单卡会 OOM（11-14 交接 §8 已记）。
两臂都用只读 bind-mount 把 stage1 改到 `"1"`、暴露 2 张卡，其余逐字相同。

| | 热态耗时 | 分卡峰值 |
| --- | --- | --- |
| BASE | 0.900 s | GPU0 14991 / GPU1 **27419** MiB |
| NEW | 0.759 / 0.637 s | GPU0 16139 / GPU1 **4669** MiB / GPU2 1033 / GPU3 1033 |

输出正确性：NEW 手打一条 `/v1/audio/speech` → 200、103724 字节、合法 WAV 头
（`RIFF…WAVE`），stage1 的 `qwen3_tts_code2wav` 正常在跑。**不是空响应**。

⚠️ **这两组不可直接比**，标为待解释：
1. 新镜像 stage1 只占 4.7 GiB，比基线少 22.7 GiB——像 CUDA graph 池没有按
   `max_num_seqs:32 × max_model_len:32768` 预抓；若如此，单流更快但高并发下会退化，
   必须补 conc8/conc16 才能定论。
2. 新镜像 GPU2/GPU3 各有 1033 MiB 占用，而容器只应看到 0/1 两张卡；说明有组件绕过了
   `CUDA_VISIBLE_DEVICES` 摸到了全部 4 张卡。这一点本身值得单独查。

## md5 逐位比对（h3-ref2va，seed=42，6 步，同机 gpu40）

两次独立运行，每臂各自稳定：

| 臂 | sha256（两次运行） |
| --- | --- |
| BASE（现网） | `403f04681e6ce905e6126f8c2c9e3fc589db2a47c010c366600ac8d4dfbc49a7` |
| NEW（同步后） | `89ef85fb36805db74c0d1ad15e0230a7b721588fa601755b588e305f0fa08eb4` |

**两臂内部都可复现，但两臂之间不一致** → 数值路径变了，不满足手册「同 seed 逐位一致」。

定位到单一原因：本仓合并时把「单块 MLP 路径」优先交给我方沿用的上游
`fc1_swiglu` 融合核（`minimax_h3_blocks.py::_fuse_fc1_swiglu`）。它不是
`fc1 → act_fn` 的逐位等价实现，而且更吃显存——同一处改动同时解释了
md5 漂移**和**此前的 +0.75~0.85 GiB/卡显存回归。

处置：融合改为 **opt-in**（`VLLM_OMNI_H3_FUSE_FC1_SWIGLU=1`），默认关闭，
恢复与发布镜像一致的数值路径与显存占用。融合能力保留，待画质 A/B 通过后再按部署开启。

## 更正：融合核**不是** md5 与显存差异的原因（2026-12-03 复测）

上一版把「md5 漂移 + 显存 +0.75~0.85 GiB/卡」归因于合并时启用的上游 `fc1_swiglu`
融合核，并按此把它改成 opt-in、重出包（`16ea8cd84` → 镜像 `sha256:c62fbbc1…`）。

**复测推翻了该归因。** 新镜像里 gate 确实生效（镜像内 `FUSE_FC1_SWIGLU` 命中 3 处，
现网镜像 0 处，说明该镜像本就早于上游 #10858），融合默认关闭，结果却是：

| | 融合开启（`44caf2a4`） | 融合关闭（`c62fbbc1`） | 现网（`cf9e6f8d`） |
| --- | --- | --- | --- |
| sha256 | `89ef85fb…` | **`89ef85fb…`（完全相同）** | `403f0468…` |
| 热态峰值 | 84016 / 83644 MiB | 83724 / 83804 MiB | 80444 / 80204 MiB |
| 热态耗时 | 82.5 / 82.4 s | 84.65 / 85.55 s | 84.6 / 85.4 s |

即：融合开/关对 sha256 **没有任何影响**（说明它在本例中是逐位等价的），对峰值也只有
~0.2 GiB 量级的影响。**md5 漂移与另外 ~0.7 GiB/卡的显存差异另有来源。**

最可能的来源是 **vLLM 0.33.0 → 0.34.0 基座本身**（kernel/算子实现变化）。这与 11-14
那轮 0.31→0.33 的经验一致：基座升级会改变数值路径。

保留融合 gate 仍然正确（未做过画质 A/B 的非等价疑点不该默认开），但**不要再把它当成
这两个问题的修复**。在文档与提交信息里这么写的部分，以本节为准。

### 待决策

1. **基座导致的数值漂移**：不能靠 md5 相等判定，必须走画质 A/B（PSNR/SSIM + 逐帧目视）。
   工具 `tools/minimax_h3_parity/compare.py` 可用。
2. **+0.75 GiB/卡 显存**：40G 卡上现网峰值约 20.05 GiB/卡，升到约 20.9 GiB/卡，
   仍余近 19 GiB，工程上可接受；但若严格按 +0.5 GiB 门限则算未过，
   需要明确"门限是否对基座升级放宽"。
3. 若要**根因级**定位（区分"基座"与"上游代码"），唯一干净的办法是用 0.33 基座 +
   我们的代码出一次包对比；但我们的代码已按 0.34 适配（MRv1 移除等），
   这条路径代价高，需先确认值得。

## 画质验收（h3-ref2va，基座升级的正确验收路径）

md5 不等不能直接判失败——手册对"差异只来自基座算子/attention 内核"给的门限是
**PSNR ≥ 45 dB 且逐帧目视无差别**。实测（ffmpeg，124 帧全量）：

| 指标 | 值 |
| --- | --- |
| 分辨率 / 帧率 / 帧数 / 音频 | 两臂完全一致（1344×736 / 24fps / 124 帧 / aac 32 kHz 立体声） |
| **PSNR** | Y 45.97 dB，**average 47.32 dB**，min 46.05 dB |
| **SSIM** | Y 0.9893，**All 0.9916** |

**≥ 45 dB，通过。** 即基座 0.33→0.34 带来的数值漂移在画质上不可见。

## 新发现：输出码率变成 3 倍

同一请求、同一分辨率帧数，编码参数 `video_codec_options = {"preset":"veryfast","threads":"0"}`
与 `crf=18` 在两臂代码里都存在，但：

| | 码率 | 文件大小 |
| --- | --- | --- |
| BASE | 2.31 Mbps | 1,581,889 B |
| NEW | **7.20 Mbps** | **4,736,358 B** |

画质更高（PSNR 47 dB 主要是这个原因之一），但**每个视频的存储与回传体积 ×3**。
这条不是性能退化，是交付成本变化，需要决策：是否把编码参数钉死以维持现网体积
（例如显式 `crf` + `preset`，或恢复走整文件编码而非分块编码）。

定位线索：`vllm_omni/diffusion/utils/chunked_video.py` 这条分块编码路径会把
`video_codec_options` 透传下去，但两臂在该路径上的默认 crf/preset 归属需要进一步确认。

## tts2 重测（健康机 gpu40，两 stage 分卡）

先前 gpu41 上的数据作废（该机随后 NOT_READY）。重测于 gpu40，两臂同机、同 2 卡覆盖档：

| | 热态耗时 | 分卡峰值 |
| --- | --- | --- |
| BASE | 1.017 / 0.944 s | GPU0 14991 / GPU1 **27419** MiB |
| NEW | 0.860 / 0.782 s | GPU0 15109 / GPU1 **3639** MiB |

- **耗时**：新镜像快 ~15%（门限内，方向有利）。
- **显存**：stage1 从 27.4 GiB 掉到 3.6 GiB，**四卡合计 42410 → 18748 MiB（−23.8 GiB）**。
  两臂各自多次测量都稳定，不是噪声。方向有利，但**极可能是 CUDA graph 池不再按
  `max_num_seqs:32 × max_model_len:32768` 预抓**——因此必须补 conc8/conc16 确认吞吐没退化，
  否则不能报"资源占用相当"（这里其实是"远低于"）。

### 音频不能做逐位比对（重要）

同一请求体、**两臂各自在单个容器内都完全确定**，但**跨容器重启就会变**：

| 容器 | 输出字节 | 三次是否一致 |
| --- | --- | --- |
| BASE（第一次启动，:40121） | 153,644 | 一致 |
| BASE（第二次启动，:40123） | **111,404** | 一致 |
| NEW（:40122） | 130,604 | 一致 |

`tts2_request.json` **没有 seed 字段**。基线自己跨重启就漂了 27%，新镜像的值落在基线
自身区间内，所以"音频变短"**不是本轮引入的回归**，但也说明：
**该用例不能用于 md5 判定**。要判 TTS 的数值一致性，必须先在请求里固定 seed ——
这是一条应补到验收表里的方法学要求。

## fl2va 复测（新镜像 `c62fbbc1`，健康机 gpu40）

| | 热态耗时 | 峰值 | 产物 |
| --- | --- | --- | --- |
| BASE | 80.48 / 78.42 s | 79244 / 79316 MiB | 2,471,666 B / 3.69 Mbps |
| NEW | **76.27 / 76.35 s** | 82444 MiB | 6,626,138 B / 10.12 Mbps |

- **耗时 −3~5%（更快）**，门限内；
- **显存 +3.1~3.2 GiB**，与 ref2va 同一量级、同一方向，印证是基座升级而非本仓代码；
- 码率同 ref2va 一样约 ×2.7。

### 画质：PSNR 未达 45 dB，但目视无结构差异

| 指标 | 值 |
| --- | --- |
| PSNR | Y 32.96 dB，**average 34.64 dB**，min 32.10，max 45.24 |
| SSIM | Y 0.9498，**All 0.9624** |

**低于手册的 45 dB 门限**（ref2va 是 47.32 dB）。已做逐帧抽样目视：第 60 帧两臂
构图、姿态、光照、背景、主体完全一致，差异集中在**杯底小标记**与细纹理——属局部
细节扰动，不是结构性漂移。

结论：fl2va 的数值差异比 ref2va 大，**单帧目视通过但门限未过**，需要
（a）更多帧的目视抽样，或（b）接受"基座升级允许低于 45 dB、以目视为主"的判定口径。
这条必须由人定，不能由我代判。

## 逐位比对（带 seed，全部同机 gpu40）

先给 music3/tts2 造了带 `"seed": 42` 的请求副本（原请求保留不动），否则跨容器重启不可复现。

| 模型 | 请求 | BASE sha256 | NEW sha256 | 结论 |
| --- | --- | --- | --- | --- |
| h3-image 2k t2i | `h3image_t2i_2k.json`（seed 42） | `167a34e9…` | **`167a34e9…`** | **逐位一致** |
| music3 | `music3_request_seed42.json` | `eb111318…`（3,694,432 B） | **`eb111318…`**（同字节数） | **逐位一致** |
| tts2 | `tts2_request_seed42.json` | `759e2487…`（103,724 B） | **`759e2487…`**（同字节数） | **逐位一致** |
| h3-ref2va | `ref2va_request.json`（seed 42） | `403f0468…` | `89ef85fb…` | 不一致，但 **PSNR 47.32 dB** 通过 |
| h3-fl2va | `fl2va_request.json`（seed 42） | — | — | 不一致，**PSNR 34.64 dB** 未达门限（第 60 帧目视无结构差异） |

**这条分野很关键**：图像与音频三条链路**完全逐位一致**，只有 H3 的**视频扩散**链路漂移。
所以不是"基座整体改了数值"，而是**基座里影响 H3 视频注意力/内核的那条路径**变了。
这把排查范围从"整个 vLLM 0.34"收窄到 H3 视频的具体算子，也说明另外三个模型没有风险。

## tts2 收入确认（带 seed）

- 冷态：BASE 3.010 s / NEW 2.634 s
- 热态：BASE 1.017 / 0.944 s → **NEW 0.860 / 0.782 s（快 ~15%）**
- 峰值：BASE 42410 MiB（stage1 27419）→ **NEW 18748 MiB（stage1 3639）**
- 音频：seed 42 下**逐位一致**，因此先前"音频变短"确认是**无 seed 时的重启漂移**，不是回归。

## 🔴 tts2 并发吞吐回归（阻断级）

单流看着是"更快"，但**并发一来就塌**。同一容器内多轮测量，两臂各自稳定：

| 并发 | BASE 实时倍率 | NEW 实时倍率 | BASE 单请求中位 | NEW 单请求中位 |
| --- | --- | --- | --- | --- |
| conc 1 | 3.04 / 3.06x | 3.33x | 0.705 s | 0.961 s |
| conc 8 | **20.46 / 21.52x** | **3.60 / 3.63 / 3.65x** | 1.163 s | 4.42 s |
| conc 16 | **35.43 / 35.51x** | **3.61 / 3.64x** | 1.334 s | 7.92 s |

**conc16 吞吐从 35.5x 掉到 3.6x（约 10 倍退化），单请求延迟从 1.33 s 涨到 7.92 s（6 倍）。**
新镜像的吞吐**完全不能随并发增长**（1→8→16 恒定在 3.6x），即**没有批处理**。

### 证据链

1. **日志**：stage1（`qwen3_tts_code2wav`）在 conc16 下逐条串行处理，
   时间戳 `22:25:28 / :29 / :30 …` 一条一秒，完全看不出成批。
2. **显存**：stage1 从 27419 MiB 掉到 3639 MiB——正是"不再按
   `max_num_seqs:32 × max_model_len:32768` 预抓 CUDA graph / 不做批"的形状。
   所以先前记的 −23.8 GiB **不是收益，是退化的副作用**。
3. **配置已排除**：两镜像内的 `breeze_tts_2_throughput.yaml` 逐字节相同
   （62 行、diff 为空，两 stage 都是 `max_num_seqs: 32`、无显式 `model_runner`）。
4. **数值仍逐位一致**（seed 42），所以这是**纯吞吐回归**，不是精度问题。

### 定性

现网 tts2 是 5 副本、`max_num_seqs: 32` 的吞吐档，靠的就是批处理。
退化成串行后单副本吞吐约为原来的 **1/10**，**不能上线**。

最可疑的方向：上游把 Breeze stage0 迁到 Model Runner V2（#10399）以及随之而来的
codec 批处理路径变化；需要在那条提交链上定位 stage1 为什么不再成批。

**这一条优先于其它所有待决项。** 其它模型（h3-image / music3 / H3 视频）都没有
吞吐回归的证据；tts2 是唯一一个"单流看起来变好、并发实际崩掉"的，也说明**单流
基准会掩盖批处理类回归**——这次是靠并发用例才抓到的。

## ✅ tts2 吞吐回归的根因：V1 → V2 强制迁移（不是配置、不是我们的合并代码）

两次假设被证伪后，对比两镜像的默认 runner 拿到决定性证据：

| 镜像 | `stage_config.py` 默认 `model_runner` | V1 runner 类 |
| --- | --- | --- |
| 旧（现网） | **`"v1"`** | 存在（worker/ 下 5 个 model_runner 文件） |
| 新（同步后） | **`"v2"`** | 已删除（上游 #10365） |

`breeze_tts_2_throughput.yaml` **没有写 `model_runner`**，于是：

- 旧镜像两个 stage 都跑 **Model Runner V1** → 会批处理、有 CUDA graph 池
  （stage1 27.4 GiB）→ conc16 **35.5x**；
- 新镜像被迫跑 **Model Runner V2** → stage1 逐条处理、无图池（stage1 3.6 GiB）
  → conc16 **3.6x**。

日志里 `stage-0 Bound native MRv2 connector read` 与之吻合。

### 被证伪的两个假设（记下来免得重走）

1. 我上一轮猜"融合核导致 md5/显存差异"——复测 sha256 完全相同，证伪。
2. 这轮猜"缺 `decode_cudagraph_batch_sizes` / `decode_batch_max_size` 配置"——给 stage1
   加上 `[1,2,4,8,16,32]` + `decode_batch_max_size: 32` 后，conc8/16 仍是 3.58/3.62x，
   显存仍是 18750 MiB，**毫无变化**，证伪。

### 影响面比 tts2 更大（重要）

任何**没有显式写 `model_runner`** 的现网档，在这次升级后都从 V1 静默换到 V2。
已知涉及：

- **tts2**（Breeze-TTS-2）：已实测，并发吞吐 −90%；
- **Drama3**：我在 A1 里把 stage1 显式改成 v2，等于同样迁移；**A1 目前只验了
  "启动 + 单流 3.19s"，没有验并发**。按 tts2 的前车之鉴，Drama3 也必须补并发用例，
  否则可能同样是"单流看着正常、并发塌掉"。

### 结论

tts2 **不能在新基座上上线**，除非：
(a) 上游把 Breeze codec 的批处理补到 MRv2；或
(b) 我们为 tts2 保留 V1（与"V1 已删除"冲突，需要单独维护）；或
(c) 用多副本横向扩展补偿单副本 1/10 的吞吐（成本上不划算，且要重测 conc 曲线）。

## 码率 ×2.7 的根因（已定位并验证修复）

x264 会把完整编码参数写进码流 SEI，直接读两个产物即得：

| 产物 | x264 options（节选） | 等效 preset |
| --- | --- | --- |
| 现网基线 | `cabac=1 ref=1 deblock=1:0:0 analyse=0x3:0x113 me=hex subme=2 … 8x8dct=1` | **veryfast** |
| 同步后 | `cabac=0 ref=1 deblock=0:0:0 analyse=0:0 me=dia subme=0 … 8x8dct=0` | **ultrafast** |

### 机制

新镜像的 `entrypoints/openai/serving_video.py:758-766` 会在满足条件时**自动把
`preencode_mp4` 打开**（上游 #10861「默认在 worker 上预编码 MP4」）：

```python
default_fps = self.preencode_mp4_default_fps          # 来自 model_metadata
if (default_fps is not None and "preencode_mp4" not in gen_params.extra_args
        and video_encoder_backend == "pyav" and not enable_frame_interpolation
        and (not fps_provided or vp.fps == default_fps)):
    gen_params.extra_args["preencode_mp4"] = True
```

而 worker 侧那条路径的码率参数默认是
`{"preset": "ultrafast", "threads": "0"}`（`pipeline_minimax_h3.py:6069/6232`）。
我方在服务端路径上设的 `veryfast` 因此**被绕过**——这也是"`encode` 阶段消失、
改成 `save` 阶段"的原因。

### 验证：保持预编码、只把编码参数改回 veryfast

给请求加 `extra_params.video_codec_options = {"preset":"veryfast","threads":"0"}` 后：

| | 基线 | 新镜像（ultrafast） | 新镜像（veryfast） |
| --- | --- | --- | --- |
| 文件大小 | 1,581,889 B | 4,736,358 B | **1,583,528 B** |
| 码率 | 2,312,000 | 7,197,572 | **2,314,230** |
| cabac/8x8dct | 1 / 1 | 0 / 0 | **1 / 1** |

**体积与码率回到基线水平，且保留了上游 worker 侧预编码的延迟收益。**

## 回答「码率是否导致了耗时与资源变化」

**没有。** 同一次测量里三个臂的耗时与显存：

| 臂 | 热态耗时 | 每卡峰值 |
| --- | --- | --- |
| 基线（veryfast，服务端编码） | 84.64 / 84.56 s | 20051 / 20111 MiB |
| 新镜像（ultrafast，worker 预编码） | 84.72 / 84.61 s | 24433 / 23527 / 24007 / 24189（run2） |
| 新镜像（veryfast，worker 预编码） | 84.66 s | **24433 MiB（最高）** |

- 耗时三者一致（±0.1%），码率不影响耗时；
- **veryfast 那一臂显存反而最高**，所以码率/编码档**不是显存上升的原因**。

显存这项本身的测量噪声很大：新镜像多次测得每卡 20.79 ~ 24.43 GiB，基线却稳定在
20.05~20.11 GiB。取最低值算 +0.74 GiB/卡、取最高值算 +4.3 GiB/卡。**该指标的结论
必须用多次取样的尾部才对**，单次数据不足以判定是否超 +0.5 GiB 门限。

## 更正：Drama 3 不是现网模型，A1 没有 v1 基线

对比两镜像内 `/deploy-configs/` 的实际清单：

- **旧镜像（现网 `cf9e6f8d`）**：24 份档，**没有 drama3**，也没有 `ming-image-02-a100`；
- **新镜像（`c62fbbc1`）**：多出 `drama3_int4_a100_40g{,_dual}.yaml` 与 `ming-image-02-a100/`。

结合先前查到的「GPUStack 里没有 drama3 模型」，结论是：
**Drama 3 是本轮在新基座上首次接入的新模型，不是现网在跑的模型。**
它之所以"原来写 v1"，是因为它的档是在 0.33 时代照着当时的默认写的，
从未在 0.33 上部署过。

因此：

1. **A1 的性质变了**：不是"把现网模型从 v1 迁到 v2 并验证不劣化"，
   而是"新模型在新基座上能不能跑"。已验：启动 `/health=200`、出声正确、
   单流热态 3.19 s。**通过。**
2. **Drama 3 没有 v1 基线可比**（旧镜像无此档、V1 也已删除）。
   我在新镜像 v2 上测到的并发是 **conc8 1.49x / conc16 1.51x（吞吐是平的）**。
   这个数字本身偏低，但**它是这个模型+配置在 A100 上的固有表现，不是本轮同步引入的回归**——
   没有对照臂可以证明"以前更好"。
3. **tts2 的对比仍然成立**：它既是 GPUStack 现网 5 副本模型，档也在旧镜像里存在、
   默认走 v1，是唯一有真实 v1↔v2 前后对照的模型。

### 对下一步的影响

- Drama 3 的并发（1.5x）应作为**新模型接入的待优化项**登记，而不是回归项；
- tts2 的 10 倍吞吐退化仍是**唯一确认的阻断性回归**，且根因（MRv2 下 codec 不成批）
  需要上游修复或为 tts2 保留 V1。
