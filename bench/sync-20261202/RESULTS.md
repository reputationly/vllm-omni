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
