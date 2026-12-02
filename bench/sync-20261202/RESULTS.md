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
