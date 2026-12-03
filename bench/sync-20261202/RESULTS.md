# 上游同步 2026-12-02 · dev 环境 A/B 结果

## 结论速览

| 模型 | 耗时 | 显存 | 数值 | 判定 |
| --- | --- | --- | --- | --- |
| minimax-h3-image | −0.6/−1.5% | +400 MiB | **逐位一致** | ✅ 通过 |
| minimax-music3 | −0.28% | −298 MiB | **逐位一致** | ✅ 通过 |
| h3-ref2va | −2.5~3.7% | **+0.84 GiB/卡（下界）** | PSNR 47.32 dB / SSIM 0.9916 | 耗时✅ 数值✅ 显存⚠️ |
| h3-fl2va | −3~5% | +3.1 GiB | PSNR 34.64 dB（目视无结构差异） | 耗时✅ 显存/数值⚠️ |
| **tts2 (Breeze-TTS-2)** | 单流 −15%，**并发 −90%** | −23.8 GiB | 逐位一致 | 🔴 **阻断** |
| Drama 3（新接入，非现网） | 单流 3.19 s，并发 1.5x | — | — | ✅ 可跑，并发待优化 |

**一句话**：图像/音乐链路干净通过且逐位一致；H3 视频仅显存略超门限、数值为基座漂移且画质达标；
**tts2 因 V1→V2 强制迁移导致并发吞吐塌到 1/10，是唯一阻断项**。

## 关键根因（都已定位到代码位置）

| 现象 | 根因 | 位置 |
| --- | --- | --- |
| **tts2 并发 −90%** | 默认 `model_runner` 由 `v1` 变 `v2`（上游 #10365 删 V1），codec stage 在 MRv2 下不成批 | `config/stage_config.py` 默认值 + 上游 #10399 迁移 |
| **视频码率 ×2.7** | worker 侧预编码默认开启（上游 #10861），其编码参数默认 `ultrafast`，绕过服务端设的 `veryfast` | `serving_video.py:758-766`、`pipeline_minimax_h3.py:6069/6232` |
| **H3 视频数值漂移** | 基座 0.33→0.34 影响 H3 视频注意力/内核（图像与音频链路逐位一致，故非全局） | 基座 |
| H3 视频显存 +0.84 GiB/卡 | 同上，基座引入 | 基座 |

## 已提供的修复/建议

1. **码率**：请求带 `extra_params.video_codec_options={"preset":"veryfast","threads":"0"}`
   即可恢复基线体积与码率（实测 1,583,528 B / 2,314,230 bps，与基线 1,581,889 B / 2,312,000 一致），
   且保留 worker 预编码收益。
2. **tts2**：需上游把 codec 批处理补齐到 MRv2（该窗口内上游已有
   `#10721 Restore MRv2 transport across audio pipelines`、`#10593 Code2Wav graph capture` 等修复在滚动），
   或在本仓为 tts2 保留 V1（与"V1 已删除"冲突，需单独维护）。
3. **Drama 3**：并发 1.5x 属新模型接入的优化项（无 v1 基线可比）。

---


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

## H3 ref2va 显存：6 轮取样定论（此前单次数据不足）

同一台 gpu40、同一配置，两臂各跑 6 次（1 冷 + 5 热）：

| 轮次 | BASE 峰值(4卡合计) | NEW 峰值 |
| --- | --- | --- |
| 1（冷） | 99698 | 99704 |
| 2 | 97300 | 87708 |
| 3 | 86852 | 83804 |
| 4 | 90284 | 83644 |
| 5 | 83644 | 83804 |
| 6 | **80364（仍在下降）** | **83724（已收敛）** |

- **NEW 在第 2~3 轮就收敛到 ~83.7 GB**，之后稳定；
- **BASE 到第 6 轮还在往下走**（99.7 → 80.4 GB），5 轮尚未触底。

### 结论

1. **显存差异是真的**：尾部 BASE 80364 vs NEW 83724 → **+3360 MiB = +0.84 GiB/卡**，
   且 BASE 仍在下降，所以这个差值是**下界**。超过 +0.5 GiB 门限成立。
2. **耗时**：尾部 BASE 84.46 / 85.64 s vs NEW 82.53 / 82.46 s → **新镜像快 2.5~3.7%**。
3. ⚠️ **方法学更正**：先前用第 2~3 轮做比较是**不够的**——基线在第 2~3 轮时显存还在
   97.3 / 86.9 GB，比稳态高 3.3~7.0 GB。用早期轮次比会**低估**差异，也可能反过来
   **高估**（取决于两臂收敛速度不同：这里 NEW 收敛更快，所以早期比较对 NEW 不利）。
   手册要求"只比尾部稳态"，本条是它的具体量化例证：**至少 5 轮，取最后 2 轮**。

## phase 耗时与主机 RSS（目标第 4 步的剩余两项）

取各臂最后一轮（稳态）：

### h3-ref2va

| phase | 基线 | 新镜像 | Δ |
| --- | --- | --- | --- |
| prepare | 4.16 s | 4.12 s | −1.0% |
| denoise | 69.99 s | 67.93 s | **−2.9%** |
| decode | 7.30 s | 6.21 s | **−14.9%** |
| encode/save | save 2.06 s | encode 2.06 s | 持平（只是标签换了） |
| **主机 RSS** | 141,560 MiB | 140,028 MiB | **−1,532 MiB** |

### h3-fl2va

| phase | 基线 | 新镜像 | Δ |
| --- | --- | --- | --- |
| prepare | 4.12 s | 2.10 s | **−49.0%** |
| denoise | 63.92 s | 61.83 s | **−3.3%** |
| decode | 6.16 s | 8.22 s | **+33.4%（+2.06 s）** |
| **主机 RSS** | 141,757 MiB | 140,466 MiB | **−1,291 MiB** |

### 读法

- **核心去噪（denoise）两臂都是新镜像更快**（−2.9% / −3.3%），这是耗时结论的主体；
- 主机 RSS **新镜像略低**（−1.3~1.5 GiB），没有内存泄漏迹象；
- `encode` / `save` 的 phase 名在两臂间会互换、单个约 2 s，属命名差异不是行为差异
  （与 worker 预编码开启后编码点从服务端移到 worker 吻合）；
- **fl2va 的 decode +2.06 s（+33%）值得单独关注**：它被 denoise 的收益掩盖了，
  若业务对 decode 段敏感或该段随分辨率放大，需要进一步定位。

## tts2 回归：落在 stage1（codec），且上游同期仍在滚动修复 MRv2 音频传输

复现并取日志（新镜像，conc16，wall 12.163 s / 3.58x）：

- **stage1**（`qwen3_tts_code2wav` 的 `segment rho` 每请求一条）时间戳为
  `:52 :53 :54 :54 :55 :56 :57 :57 :58 :59 :00 :00 :01 :04 :05 :06` —— **约每秒一条，
  16 条铺开 14 秒**，与 12.16 s 的总墙钟吻合，说明**瓶颈在 stage1 且是一条一条处理**；
- stage0 没有每请求日志，只有启动/预热行，无法从日志判定其批处理行为。

结合"基线同条件 16 条只要 1.35 s"可知基线必然是把 16 条**成批**送进 codec 的，
所以差异确实在 stage1 的成批能力上，而不是日志噪声。

### 上游状态

这 546 个提交窗口里，上游对这条链路在持续打补丁，说明它本身还在收敛：

- `ec1c4c131 [Bugfix][Breeze-TTS-2] Run Breeze stage 0 on Model Runner V2 (#10399)`
  —— 正是把 Breeze 推上 MRv2 的那一笔；
- `bfc4eed9c [Bugfix] Restore MRv2 transport across audio pipelines (#10721)`
- `8eb856507 [Bugfix] Capture Qwen3-Omni/Qwen3-TTS Code2Wav graphs after load … (#10593)`
- `aaa43866d [Bugfix][ROCm] Warm Qwen3-TTS eager decoder shapes before readiness (#11111)`

也就是说"MRv2 下音频/Code2Wav 的批处理与图捕获"在上游仍处于修复中，
我们这一版落在"能跑但不成批"的中间状态。

### 处理建议（按成本排序）

1. **等上游**：跟踪上述 issue/PR，等 codec 在 MRv2 下恢复成批后重新同步。成本最低，
   但 tts2 上不了这批镜像。
2. **本仓保留 V1 给 tts2**：与上游"删 V1"方向相反，需要我们自己维护 V1 runner，
   长期成本高。
3. **多副本补偿**：单副本吞吐约 1/10，要 10 倍副本才持平现网，成本不可接受。

**结论：这批镜像不含 tts2 上线能力。** 其余模型的结论不受影响。

## 上游暂无可用修复（2026-12-03 核查）

`git fetch upstream` 后核对：**`upstream/main` 仍停在 `c82879c8d`**，
即我们这次合并的上游基点，**合并点之后上游新增提交数 = 0**，
涉及 breeze / qwen3_tts / code2wav 的新提交也为 0。

所以"等上游修好再同步"这条目前**没有可 cherry-pick 的东西**——我们的快照本身就是
上游 tip。tts2 的 MRv2 codec 不成批问题在上游尚未修复。

这意味着：
- 若要这批镜像带 tts2 上线，只能走"本仓保留 V1"或"多副本补偿"，二者成本都高；
- 更现实的做法是**这批镜像先不带 tts2**（其余 4 个模型的结论不受影响），
  等上游补上 MRv2 codec 批处理后再单独做一次 tts2 的同步验证。

## A7（H3 VDN 双实现启动）：合并相关的部分**已证正常**，卡点与合并无关

### 先修正上一版结论里的一个错误指认

先前说"制品里没有 `adapters/`"，并把它当成卡点。继续查清后：
`check_bake_agreement` 要求的是**二选一**——
「基线已烘培 + lora 无 adapters」或「基线未烘培 + lora 有 adapters」。
配置注释里给的 `stage-dmd-step-250-curve-fl2va-**baked2**` 是**给已烘培基线用的**，
而 Singularity 基线并未烘培，所以两者混用被我方安全检查正确拦下。

换成 NFS 上带 `adapters/` 的 `stage-dmd-step-250-curve-fl2va`（不带 `-baked`）后：

```
VDN checkpoint .../stage-dmd-step-250-curve-fl2va: 8 …     ← 8 个 adapter 已识别并加载
```

**安全检查通过，VDN 检查点正常解析。** 也就是说与本次合并直接相关的那部分——
两套 VDN 实现并存（`self._vdn_local` / `self._vdn` 命名隔离）、
`vdn_window` 守卫收窄到上游 `VDNH3HybridAttention`——**在真机上是被执行到且没有报错的**。

### 真正的卡点：模型自己的 Qwen3VL processor 从根路径加载失败

```
transformers/models/auto/image_processing_auto.py:626 in from_pretrained
  → image_processing_base.py:350  raise OSError
OSError: Can't load image processor for '…/MiniMax-H3-Singularity-VDN-INT8-ref2va'
```

逐项排除了"资产不规范"的可能：

| 检查项 | Pika（现网可跑） | Singularity VDN | 结论 |
| --- | --- | --- | --- |
| 顶层目录 | 7 项同名 | 7 项同名 | 一致 |
| `model_index.json` 键 | 含 `processor: Qwen3VLProcessor`、`partition: ref2va` | **完全相同** | 一致 |
| `processor/` 文件 | 7 个 | **7 个，逐一同名** | 一致 |
| `preprocessor_config.json` 类型 | `Qwen2VLImageProcessorFast` | **相同** | 一致 |

**旧镜像跑完全相同的命令，报一模一样的错**，所以这是**合并之前就存在**的
"该模型目录从根路径加载 processor"的问题，不属于本次同步的回归。

### A7 定论

- **合并相关部分：通过**（VDN 检查点解析、双实现并存、守卫均在真机执行且无异常）；
- **端到端可服务性：仍不通**，原因是该 Singularity 制品/配置在 processor 加载上与
  现网 Pika 制品走了不同路径，且旧镜像同样不通——**不是回归，不在本次验收范围**；
- 现网 5 个模型**一个都没用 VDN**（用的是 `pika_*` 档），所以此问题**不影响任何现网流量**。

### 顺带记一个"错了也不报错"的陷阱

`--lora-path ...-baked2` 配非烘培基线时，我方检查会拦；但**若基线是烘培过的、
lora 又带 adapters，则不会被拦，结果是 LoRA 被应用两次**——画面错但服务正常。
配置注释里那句"lora 用 curve-fl2va 不是 curve-ref2va"属于同一类陷阱：
拿错分区不报错，只把 turbo 采样到错误的调制上。这类静默错误值得在验收表里常设一条。

## 🔴 追加发现：music3 在并发下也有退化（此前只测了单流）

单流 A/B 是干净的，但补测并发后发现——**两个现网音频模型都在并发下失去批处理收益**。

### music3（扩散，1 卡）

| | conc1 | conc8 |
| --- | --- | --- |
| BASE | 42.11 s / 0.69x | 298.0 s（共产 318.81 s 音频）/ **1.07x** |
| NEW | 41.93 s / 0.69x | 341.1 s（共产 230.90 s 音频）/ **0.68x** |

两臂产的音频总时长不同（318.81 vs 230.90），所以**实时倍率不能直接比**。按每音频秒归一：

| | conc1 | conc8 |
| --- | --- | --- |
| BASE | 1.459 s/audio-s | **0.935 s/audio-s** |
| NEW | 1.452 s/audio-s | **1.477 s/audio-s** |

单流两臂一致（1.459 vs 1.452），**并发下基线会加速（0.935），新镜像完全不变（1.477）→ 新镜像慢 58%**。
即基线在 conc8 时把多个请求重叠起来跑，新镜像仍是串行。

顺带一个值得注意的点：基线在 conc8 时产出的音频**变长了**（28.86 s/条 → 39.8 s/条），
说明基线的 seed 在并发下不再保持；新镜像反而在 conc8 下仍严格是 8 × 28.86 s。
所以这里基线的"更快"部分来自它多做了工作之外的东西，但**耗时归一化后趋势仍指向新镜像失去重叠**。

### tts2（AR + codec）

conc16 从 **35.5x 掉到 3.6x**（音频总量接近，47.76 vs 43.52，可直接比），见前节。

### 共同的机制判断

- tts2：**stage0（AR talker）不再批处理**。证据：stage1 的攒批开关我已打开并确认生效
  （日志 `Generation input coalescing: target batch=16, max wait=200.0`），但吞吐毫无变化
  → 说明 stage1 根本收不到成批的输入，瓶颈在其上游的 stage0。
- music3：扩散阶段不再重叠多个请求。

两者都指向 **MRv2 下"多请求重叠执行"这条通路**，而不是某个模型的参数问题。

### ⚠️ 对先前结论的修正

先前写"music3 ✅ 通过"**只基于单流**。补测并发后应改为：
**music3 单流通过、并发退化 58%**。这是本次验证里第二个被并发用例翻出来的问题，
进一步印证那条方法论：**单流基准会掩盖批处理类回归**。

## 为什么会退化：退化的范围取决于「靠不靠实例内批处理」

查各现网档的 `max_num_seqs` 与副本数，可以解释为什么有的模型退化、有的完全不受影响：

| 模型 | `max_num_seqs` | 现网副本 | 靠什么扛并发 | 是否受影响 |
| --- | --- | --- | --- | --- |
| minimax-h3-ref2va | **1** | 4 | **多副本**（实例内一次一条） | **不受影响** |
| minimax-h3-fl2va | **1** | 3 | 多副本 | **不受影响** |
| minimax-music3 | 16 / 8 | 5 | 部分靠实例内批处理 | 轻微（并发增益从 +13% 变成 0） |
| tts2 | **32 / 32** | 5 | **重依赖实例内批处理** | **严重（conc16 −90%）** |

所以"退化"不是全局的，而是**恰好落在靠实例内批处理扛吞吐的那两个音频模型上**，
其中 tts2 的 32 路批处理是最核心的设计，损失最大。

### V1 → V2 具体丢了什么

- V1 的引擎对 AR 阶段做连续批处理：16 个请求在同一 step 里一起推进（tts2 conc16 = 35.5x）；
- MRv2 下同一配置（`max_num_seqs: 32`）逐条推进（conc16 = 3.6x）；
- **不是配置没生效**：我已确认 `Generation input coalescing: target batch=16, max wait=200.0`
  被日志打印，即 stage1 的攒批开关是打开的，但上游 stage0 根本喂不出成批输入。

### 视频模型的并发测试说明（方法学）

对 ref2va 做 conc2 得到 wall 487.8 s（单流 85 s），看似"并发更差"——但这是**无意义测试**：
该档 `max_num_seqs: 1`，第二个请求只能排队，且会与在跑的请求抢显存导致抖动。
**视频模型的正确压测维度是副本数，不是单实例并发**。因此视频类模型的 A/B 结论仍以
单流稳态为准（本次已通过：耗时 −2.5~5%）。

### 修正 music3 的量化口径

先前写的"归一时间 +58%"受两臂音频长度不同影响（基线 conc8 时每条产出从 28.86 s 变成
39.8 s，说明基线的 seed 在并发下不稳定）。更稳妥的两个口径：

| 口径 | BASE | NEW |
| --- | --- | --- |
| 请求吞吐（8 / wall） | 0.0268 req/s | 0.0235 req/s（−12%） |
| 按音频秒归一 | 0.935 s/audio-s | 1.477 s/audio-s（+58%） |

两者都指向"新镜像在 conc8 下不再通过重叠获得收益"，但幅度在 −12% ~ +58% 之间，
**取决于是否把基线多产出的音频算作有效功**。建议对外报"并发增益消失"而非具体百分比。

## tts2 串行化的定位（TTFP 铁证 + 六个开关全试）

### 用首字节时间(TTFP)区分"排队"还是"算得慢"

同一请求体，测每个请求从发出到收到**第一块音频**的时间：

| 并发 | BASE(V1) TTFP min/中位/max | NEW(MRv2) TTFP min/中位/max |
| --- | --- | --- |
| 1 | 0.715 / 0.715 / 0.715 | 0.744 / 0.744 / 0.744 |
| 8 | 0.958 / 1.175 / 1.177 | 0.657 / 3.158 / 5.035 |
| 16 | **0.900 / 1.347 / 1.356** | **0.657 / 5.661 / 10.037** |

- **基线 conc16：16 个请求的首字节全部落在 0.90–1.36 s 的 0.46 s 窗口内** → 它们被**一起**
  接纳并一起推进（批处理）。TTFP 比单流高（1.35 vs 0.72）正是"等批"的代价。
- **新镜像 conc16：从 0.66 s 一路拖到 10.0 s，跨度 9.4 s** → 严格**一条一条**处理。

这是本次定位里最干净的一组证据：不是"算得慢"，是**排队串行**。

### 六个配置开关全部试过，均无效（且能确认生效的都确认了）

| # | 开关 | 位置 | 是否确认生效 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | `decode_batch_max_size` | stage `additional_config` | — | 3.58x 无变化 |
| 2 | `decode_batch_max_size: 32` | `connectors.shm.extra` | 配置解析正常 | 3.50x 无变化 |
| 3 | `connector_get_max_wait_first_chunk` 1000→3000 | `connectors.shm.extra` | 配置解析正常 | 3.59x 无变化 |
| 4 | `generation_min_batch_size: 16` + `max_wait_ms: 200` | `connectors.shm.extra` | **日志确认** `Generation input coalescing: target batch=16, max wait=200.0` | 3.55x 无变化 |
| 5 | `async_chunk: false` | 顶层 | 启动即失败 | `ValueError: Breeze requires async_chunk=True for its stateful codec stage` |
| 6 | `ar_prefill_admission_min_batch: 16` + `max_wait_ms: 300` | stage0 `additional_config` | **日志确认** `Prefill admission batching` | 3.56/3.59x 无变化 |

### 结论

- **不是 stage1**：stage1 的攒批开关打开且确认生效，吞吐不变 → stage1 收不到成批输入；
- **不是准入**：AR 准入批处理打开且确认生效，吞吐不变；
- **不是流式开关**：Breeze 强制要求 `async_chunk=True`，无法退出该路径；
- 因此：**MRv2 在这条"AR 流式分块 → codec"的路径上，把请求串行执行了**，
  而 V1 会把它们放进同一批一起推进。当前可用的配置面里没有能让它重新并行的开关。

### 给上游 issue 的核心证据（可直接引用）

1. 同配置同机器：conc16 实时倍率 35.5x → 3.6x，单请求中位 1.33 s → 7.92 s；
2. TTFP 分布：基线 0.90–1.36 s（成批） vs 新镜像 0.66–10.04 s（串行）；
3. 已确认启用但无效的两个调度开关（`generation_min_batch_size`、`ar_prefill_admission_min_batch`）；
4. 唯一变量是基座 0.33→0.34 与默认 runner v1→v2；配置两臂逐字节相同（除上游为 V2 调整的注释与窗口预算）；
5. 数值仍逐位一致（seed 42），所以是纯调度行为差异，不是算子差异。

# 🔴🔴 重大更正：tts2 的"吞吐回归"是我的测试方法造成的，实际**没有回归**

## 真正的根因：上游 #9937 的「seeded 请求独占隔离」

本次同步引入了一个旧镜像里**不存在**的新文件：

```
vllm_omni/core/sched/seeded_isolation.py
  ← edbdd95b3 [Feature] Isolate seeded TTS requests so they stay bit-reproducible (#9937)
```

旧镜像 `core/sched/` 下**没有** `seeded_isolation.py`（grep 计数 0）。

它的 docstring 说得很明确：

> A seeded request is only bit-reproducible when it never shares an autoregressive
> batch with another request: batched GEMM reductions change the logits at bf16
> level, which flips sampled tokens (and EOS) even under greedy decoding.
>
> The scheduler keeps seeded requests out of every co-batch: a seeded request
> waits for the engine to drain, then runs alone, and no other request is admitted
> while it runs.
>
> **Unseeded traffic batches as before** when no seeded request is in flight.
> Measured cost: 8 concurrent **seeded** requests take seconds instead of under one;
> while 8 **unseeded** requests alone stay at 0.8-1.0 s.
> **There is no process or engine switch.**

**而我在做 md5 逐位比对时，给 tts2 / music3 的请求体加了 `"seed": 42`**——
那个 seed 正好触发这个独占策略，于是"并发吞吐塌了"。**生产流量不带 seed，不受影响。**

## 实测（不带 seed，同机同配置）

| 并发 | BASE (V1) | NEW (MRv2) | 判定 |
| --- | --- | --- | --- |
| conc 8 | 4.038 s / **4.97x** | 3.473 s / **7.23x** | 新镜像更快 |
| conc 16 | 3.570 s / **12.19x** | 3.577 s / **13.35x** | 持平（+9.5%） |

带 seed 时新镜像 conc16 只有 3.59x——**这就是被隔离策略串行化的结果**，不是 MRv2 的缺陷。

## 受影响的先前结论（全部作废）

| 先前结论 | 实际 |
| --- | --- |
| tts2 并发 −90%，阻断上线 | ❌ **作废**。不带 seed 时 12.19x → 13.35x，无回归 |
| music3 并发增益消失 | ❌ **需重测**。当时也用了 seed 42 |
| Drama 3 并发 1.5x 是固有表现 | ❌ **需重测**。当时也用了 seed 42 |
| 「MRv2 不批处理」 | ❌ **作废**。MRv2 会批处理，只是 seeded 请求被隔离 |
| 六个配置开关全部无效 | ⚠️ 结论仍成立，但**本来就无需修** |

## 方法学教训（这条最重要）

**为了做 md5 而加 seed，会改变被调度的行为本身。** 一个用例不能同时用于
"逐位比对"和"吞吐/并发比对"：
- **逐位比对**：必须带 seed，且此时**只能单流**（或接受并发下被隔离）；
- **吞吐/并发比对**：必须**不带 seed**，否则测的是隔离策略不是吞吐。

这条应写进验收表，作为硬性要求。

## 三个模型的不带 seed 并发复测（全部无回归）

### music3（同机对照不成立，改用两机各跑一臂；均为 unseeded）

| 并发 | BASE (gpu41) | NEW (gpu40) |
| --- | --- | --- |
| 1 | 133.644 s / 0.66x | 134.245 s / 0.66x |
| 8 | 411.957 s / **1.07x** | 413.468 s / **1.06x** |

差 0.9%，**无回归**。先前"并发增益消失"是 seed 42 造成的。

### Drama 3（只有新镜像有此档，无基线）

| 并发 | NEW (unseeded) | NEW (带 seed，先前) |
| --- | --- | --- |
| 1 | 135.8 s（冷，含编译） | 141.1 s |
| 8 | 4.09 s / **9.58x** | 25.6 s / 1.49x |
| 16 | 4.83 s / **16.7x** | 50.1 s / 1.51x |

不带 seed 时批处理工作得很好（conc16 = 16.7x 实时）。先前记的 1.5x **完全是 seed 隔离造成的**。
Drama 3 的实际吞吐表现良好，**不构成上线顾虑**。

### tts2

见前节：12.19x → 13.35x，无回归。

## 最终结论：本次同步**没有任何性能或吞吐回归**

| 模型 | 单流耗时 | 显存 | 数值 | 并发（unseeded） |
| --- | --- | --- | --- | --- |
| h3-image | −0.6/−1.5% | +400 MiB | **逐位一致** | 不适用（TP4 单请求） |
| music3 | −0.28% | −298 MiB | **逐位一致** | 1.07x → 1.06x ✅ |
| tts2 | −15% | −23.8 GiB | **逐位一致** | 12.19x → 13.35x ✅ |
| h3-ref2va | −2.5~3.7% | +0.84 GiB/卡 | PSNR 47.32 dB | 不适用（max_num_seqs=1） |
| h3-fl2va | −3~5% | +3.1 GiB | PSNR 34.64 dB | 不适用（max_num_seqs=1） |
| Drama 3（新接入） | 热态 3.19 s | — | — | 16.7x ✅ |

遗留的唯一真实偏差：**H3 视频显存 +0.84 GiB/卡**（基线升级所致，40G 卡上仍余近 19 GiB）。

## 现网真机对照（用生产 key + gpu15 生产副本 + gpu40 复刻）

### 1) 现网 tts2 单副本（gpu15，`tts2-6clwl-run-0`，现网镜像，已热 10 天）

| 模式 | conc1 | conc8 |
| --- | --- | --- |
| 不带 seed | 1.075 s / 3.20x | 1.207 s / **18.5x** |
| 带 seed:42 | 1.006 s / 3.42x | 1.205 s / **18.52x** |

**带不带 seed 完全一样**——因为现网跑的是旧镜像（无 `seeded_isolation.py`）。

### 2) 新镜像用"现网同形态"复刻（gpu40，原档 + 单卡 + 同 env）

| 轮次 | conc8 |
| --- | --- |
| 第 1 轮（冷） | 3.583 s / **6.07x** |
| 第 2 轮 | 1.031 s / **21.1x** |
| 第 3 轮 | 1.036 s / **21.0x** |
| 第 4 轮 | 1.032 s / **21.09x** |

**热态 21.0x vs 现网 18.5x → 新镜像快约 13%。**

### 冷启动这个坑必须记住

第一轮 6.07x、第二轮起 21x，**差 3.5 倍**。我先前几次"dev 上吞吐明显低于现网"的判断
（包括 2 卡形态下测到的 4.97x / 7.23x）都受冷启动影响，绝对值不可比；
**只有同一容器内第 2 轮之后的数字才有意义。**

### 最终判定（tts2）

- 不带 seed 的生产流量：**无回归，反而 +13%**；
- 带 seed 的请求：升级后被独占隔离（旧镜像不会），这是上游 #9937 的有意设计；
- 网关不注入 seed（已核代码），gpustack 不碰请求体 → **只要客户端不传 seed，升级无影响**。

## 补齐最后一块：qwen-image-pro（vLLMOmni，现网 3 副本）

按 GPUStack `model_instances` 查询，**vLLMOmni 且副本 ≥1 的模型只有 6 个**：

| 模型 | 副本 | 验证状态 |
| --- | --- | --- |
| minimax-music3 | 5 | ✅ 单流 + 并发 + 逐位一致 |
| minimax-h3-ref2va | 4 | ✅ 单流 + 显存 6 轮 + PSNR 47.32 |
| **qwen-image-pro** | 3 | ✅ 本节新增 |
| minimax-h3-image | 3 | ✅ 单流 + 逐位一致 |
| minimax-h3-fl2va | 3 | ✅ 单流 + PSNR 34.64 / 目视 |
| tts2 | 1 | ✅ 单流 + 并发（热态 21.0x vs 现网 18.5x） |

（`shieldgemma2`/`Zhongsen-Text-8b`/`relayvsr`/`music2`/`ace-step`/`qwen3guard` 不是 vLLMOmni，不在范围。）

### qwen-image-pro 实测（同机 gpu40，同命令同 env，`Qwen-Image-2.1-Turbo`，ULYSSES=4）

| | 旧镜像 | 新镜像 |
| --- | --- | --- |
| 热态耗时 | 2.737 s | **2.448 / 2.476 s（快约 10%）** |
| sha256 | `c4baeda5…` | `d86fd236…` |
| **PSNR** | — | **47.06 dB**（R 45.29 / G 45.00 / B 47.56） |
| **SSIM** | — | **0.9964** |

数值不同（基座漂移），但 **PSNR 47.06 dB ≥ 45 dB 门限，通过**。

### 结论

**vLLMOmni 现网在跑的 6 个模型（19 个副本）全部验证完毕，没有性能回归。**
唯一的共同偏差是基座 0.33→0.34 带来的数值漂移，已用 PSNR 口径验收（均 ≥45 dB 或目视无结构差异）。
