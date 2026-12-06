# LongCat-Video-Avatar-1.6 接入实验报告

- 日期：2026-11-17 ~ 2026-11-19
- 模型：`meituan-longcat/LongCat-Video-Avatar-1.6`（ModelScope / HF，36.06B，MIT）
- 环境：A100-PCIE-40GB × 55 节点（4 卡/台）· 镜像 `reputationly/vllm-omni:arm64-a100-latest`
- 结论一句话：**技术上全部跑通了（单卡 / 多卡 / 720p / 30 秒长视频），但出片质量不达可交付标准；实验环境已清理，代码改动保留。**

---

## 1. 目标与背景

上游 `vllm-project/vllm-omni` 只适配到 **LongCat-Video-Avatar-1.5**，1.6（2026-11-15 发布）无人支持。本次目标：

1. 判断 1.6 与现有 1.5 实现的差距，评估适配成本；
2. 完成 1.6 的代码适配并落地权重；
3. 在真实 A100 集群上验证：能跑、跑多快、画质如何、能否多卡、能否生成官方宣称的 10 分钟视频；
4. 给出工程结论（能不能上线/做 demo）。

## 2. 环境

| 项 | 内容 |
| --- | --- |
| 调度 | 管理节点 `devm`（`dev-gpustack-manager`），55 台 worker，节点清单 `/root/lx2v-nodes.txt` |
| 算力 | 每台 4× **A100-PCIE-40GB**（不是 80G，这是本次很多结论的根源） |
| 存储 | `/nfs-models`（30T，只放权重/代码）· `/nfs-output`（10T，放产物） |
| 运行时 | 镜像 `vllm-omni:arm64-a100-latest`：vLLM 0.33.0 / torch 2.14+cu130 / py3.12 / diffusers 0.40 / transformers 5.19 |
| 代码注入 | 本地改动通过 **bind-mount 覆盖镜像 site-packages** 里的对应文件，未重建镜像 |
| 权重 | `meituan-longcat/LongCat-Video-Avatar-1.6`（52G，int8+bf16 两套）+ `meituan-longcat/LongCat-Video` 底模子目录（22G） |

## 3. 做过的尝试（按阶段）

### 阶段 A：现状核查（结论：只能 1.5，且上游也没做）

- 本地仓库与上游 `main`（`76dc41d6de3f`，2026-11-17）的 `pipeline_longcat_video_avatar.py` **逐字节相同**（1929 行，diff 0 行），仓库里 `avatar-v1.5` 硬编码 3 处。
- 上游 287 个分支无长 cat/1.6 相关；37 条 LongCat 标题的 PR/issue 中唯一接入 PR 是已合并的 #4099（1.5）；在开的 #6209（示例搬迁）、#6940（BSA 加速）都只针对 1.5。
- 结论：不是"藏在某个分支里"，是真没人做。详见 `docs/LongCat-Video-Avatar-1.6-适配评估-2026-11-17.md`。

### 阶段 B：权重落地

- 写 `scripts/download_longcat_video_avatar_16.sh`：ModelScope 主源 → hf-mirror 回退、裸 HTTP + `curl -C -` 断点续传、逐文件**字节数 + sha256** 双校验、按档位选择性下载。
- 实下 54 个文件 / **79.04 GB**，sha256 全部与仓库声明一致；`LongCat-Video` 底模只取 `text_encoder/ vae/ tokenizer/`（23.25 GB）。

### 阶段 C：1.6 代码适配

1.6 与 1.5 的差异只有蒸馏适配器的打包方式：

| | 1.5 | 1.6 |
| --- | --- | --- |
| 蒸馏 LoRA | 单个 `lora/dmd_lora.safetensors`（DMD） | `loraA/lora.safetensors`（DMD）+ `loraB/lora.safetensors`（OPSD） |
| 采样 | 8 步全用 DMD | 前 `mix_steps` 步按 `mix_alpha` 混合，其余纯 OPSD（官方默认 4 / 1.0） |

DiT 的 `config.json`、int8 量化配置、LoRA 张量数（1152）与形状（`[128,4096]`）两版完全一致，所以 transformer 结构无需改动，改的是"版本路由 + 双 LoRA 加载 + 按步切权重"：

- 版本判定：`model_type` 支持 `avatar-v1.5`/`avatar-v1.6`；未指定时按 **checkpoint 布局**自动判定（`lora/` vs `loraA/`+`loraB/`），与显式值冲突则报错；
- 双 LoRA 同时加载 + 一次 `enable_loras`，**缺失即 `FileNotFoundError`**（原实现在 1.6 上会静默跳过蒸馏 LoRA，导致"8 步蒸馏调度 + 无蒸馏权重"的坏片且无任何报错）；
- 新增 `set_lora_multiplier()`，在 8 步循环里按需切 DMD/OPSD 权重（不改 forward 结构）；
- 示例 `end2end.py` 新增 `--mix-steps/--mix-alpha`，去掉硬编码 `model_type`；
- 单测：版本别名、布局探测、下载清单、版本化 `model_index`、mix 权重表等 7 组 CPU 用例。

### 阶段 D：A100 单卡实测（先证明能跑）

| 用例 | 帧数 | 耗时 | 峰值显存 | 结果 |
| --- | ---: | ---: | ---: | --- |
| AT2V `mix_steps=4` | 5 | 27.8s | 37.6GB | ✅ |
| AI2V `mix_steps=4` | 5 | 19.6s | 37.6GB | ✅ |
| AT2V `mix_steps=0`（纯 OPSD） | 5 | 19.8s | 37.4GB | ✅ |
| AT2V 93 帧（官方默认） | 93 | 160.7s | 40.3GB | ✅（贴上限） |
| AVC 2 段，默认 KV cache | 29 | — | — | ❌ OOM |
| AVC 2 段，`offload_kv_cache=True` | 29 | 66.5s | 37.6GB | ✅ |
| AVC 2 段，`use_kv_cache=False` | 29 | 84.5s | 37.8GB | ✅ |

- **混合确实生效**：同 seed 下 `mix_steps=4` 与 `mix_steps=0` 输出平均像素差 38.7/255。
- **40G 卡的两个硬约束**：AVC 续写必须开 `offload_kv_cache=True` 或 `use_kv_cache=False`；`--no-use-int8`（bf16 31.7GB 权重）放不下。

### 阶段 E：10 分钟长视频（官方宣称）

- 架构上支持（`num_segments="auto"` 按音频自动分段，93 帧/段、复用 13 帧条件）。
- 40G 上不实用，卡在两头：
  1. **人声分离是 CPU 单线程、随音频线性增长**：4.8s 语音 21.7s；625s（10.4 分钟）音频按线性 ≈ 47 分钟，且这段时间 GPU 空转（实测长音频任务 CPU 打满一核、GPU 0%、20 分钟无产出）；
  2. **段数 × 每段耗时**：10 分钟需 ~196 段，按 ~140s/段 ≈ 7.6 小时；
  3. 显存全程贴上限（`expandable_segments: memory mapping failed with OOM` 反复出现）。
- 合计约 **8 小时/条，且零显存余量** → 在 40G 舰队上不可行。

### 阶段 F：多卡

1. **先量化"多卡现在能买什么"**：4 张卡各跑一个 93 帧请求并发 → 单请求 200s（单卡 160.7s），**聚合吞吐 3.2×**；单条延迟不变。
2. **再照 MiniMax-H3 的路线做 Ulysses 序列并行（P0）**：
   - H3 的多卡 = SP（Ulysses/Ring/AllGather-KV）+ TP + VAE patch 并行 + DLO；模型侧通过 `_sp_plan` 或 SP-aware attention 接入，引擎在 `registry._apply_sequence_parallel_if_enabled()` 统一下发；
   - 同门的 **LongCat-Image 用三行 `_sp_plan` 就接好了 SP**，说明这条路可复制；
   - Avatar 的缺口：5 处 CP 守卫（`:306/:375/:412/:783/:1346`）+ 2 处 `cp_split_hw=(1,1)` 硬编码 + RoPE 只能全网格算 + 条件帧/mask/KV cache 都是按 token 前缀索引。
   - P0 实际改动（`longcat_video_avatar_transformer.py`）：`x_embedder` 后 `sp_shard`、出口 `sp_gather`；RoPE 按 rank 切本地 span；block 区分本地/全局 shape；音频 per-frame 条件向量同步切帧；条件帧/多说话人/KV cache 在 `sp>1` 时**显式报错**（留 P1/P2）。
3. 实测（93 帧 480p 8 步）：

| 卡数 | 耗时 | 相对单卡 | Amdahl 上限 |
| --- | ---: | ---: | ---: |
| 1 | 160.7s | 1.00× | — |
| 2 | 113.8s | **1.41×** | 1.64× |
| 4 | 106.5s | **1.51×** | 2.44× |

   - 数值：单卡 vs SP 平均像素差 2.06/255（单卡重跑固有抖动 1.27/255），逐帧均匀、无帧边界异常、目视无差别；
   - **4 卡只比 2 卡快 1.07×**：SP 只切序列不切权重（每卡仍扛 31GB），all-to-all 走 PCIe，TE/VAE/音频等串行段不变。

### 阶段 G：真实素材 30 秒 AI2V（质量评估）

- 素材：用户提供的 5440×3072 酒吧歌手图 + 90s 音乐（截 30s）。
- 结果：30.00s / 832×480 / 781 帧，**1347s（22.5 分钟）**，峰值 38.0GB，16 段 AVC。
- 质量：身份/服装/场景 30 秒内保持，有自然手势；但 **画面底部出现卡拉OK字幕条且逐渐糊化**。

### 阶段 H：720p

| 配置 | 结果 |
| --- | --- |
| 93 帧无优化 | ❌ OOM（denoise，欲分配 1.98GiB，仅剩 0.8GiB） |
| 21 帧无优化 | ❌ OOM（**VAE 解码**，欲分配 678MiB） |
| 21 帧 + `offload_text_encoder` | ✅ 1312×704，130.9s，峰值 **33.5GB** |
| 93 帧 + `offload_text_encoder` | ✅ 1312×704，**539.7s**，峰值 **35.2GB** |

为此新增管线开关 `additional_config["offload_text_encoder"]=True`：条件编码完成后把 UMT5（bf16 ≈11.4GB）与 whisper（≈3GB）挪回 CPU，**省出约 14GB**，是 40G 跑 720p 的前提；代价是每次编码多约 4s PCIe 拷贝。

## 4. 遇到的问题与解决

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | `RuntimeError: Orchestrator initialization failed: No module named 'onnx2torch'` | 镜像缺依赖 | 额外装 `onnx2torch` 到 pydeps |
| 2 | `RuntimeError: Audio separation produced no vocal stem`（纯音乐/正弦也会触发） | 镜像 librosa 1.0.1，而 `audio-separator==0.44.2` 调 `librosa.get_duration(filename=...)`（1.0 改成 `path=`），分离**静默失败** | 装 `librosa==0.10.2.post1`（并记录为部署必须条件） |
| 3 | 装 `audio-separator` 卡在 `diffq` 源码构建 | 依赖链要求编译 torch 扩展 | `--no-deps` + 手工补 `beartype/pydub/audioread/future` |
| 4 | 1.6 直接跑"能出片但画面崩坏、日志无异常" | 原实现硬编码 `lora/dmd_lora.safetensors`，1.6 无此文件 → 静默跳过蒸馏 LoRA，但仍用 8 步蒸馏 sigma | 改为按版本加载并**缺失即报错** |
| 5 | `docker --gpus device=0,1` 报 `cannot set both Count and DeviceIDs` | docker CLI 需要带引号的 CSV | `--gpus '"device=0,1"'` |
| 6 | `Omni(ulysses_degree=2)` 毫无效果（输出与单卡逐像素相同） | 该 kwarg 未进入 diffusion stage 的并行配置 | 改传 `parallel_config={"ulysses_degree": N}` |
| 7 | 长音频任务"看着在跑"但 20 分钟无产出、GPU 0% | 人声分离走 onnxruntime **CPU**，随音频长度线性增长 | 定位为长视频主要瓶颈（未优化，列为后续项） |
| 8 | 720p OOM | 权重（int8 DiT 15.9 + UMT5 11.4 + whisper 3.1）+ 720p 激活/解码超 40G | 新增 `offload_text_encoder`，省 14GB |
| 9 | 加强负面提示词后视频**逐像素不变** | `use_distill=True` 强制 `guidance_scale=1.0` → CFG 关闭 → 负面词不参与 | 记录为蒸馏模式限制；字幕改用后期裁剪 |
| 10 | 生成的"卡拉OK字幕条" | **不是素材问题**（源图底部无文字），是模型按"歌手+歌曲"语义幻觉生成 | 后期裁底部（已产出干净版）；根治需关蒸馏用 CFG |
| 11 | 新加的 AVC 每段进度日志没打出来 | 未定位（模块级 logger 在 worker 中未输出） | **未解决**，记入 TODO |

## 5. 速度 / 显存总表（单台 A100-40G）

| 场景 | 帧数 | 耗时 | 峰值显存 |
| --- | ---: | ---: | ---: |
| 480p 单卡（基线） | 93 | 160.7s | 40.3GB |
| 480p + Ulysses2 | 93 | 113.8s | — |
| 480p + Ulysses4 | 93 | 106.5s | — |
| 480p 4 路并发（每卡一条） | 93×4 | 200s/条 | — |
| 720p + offload | 21 / 93 | 130.9s / 539.7s | 33.5 / 35.2GB |
| 480p 30 秒（16 段 AVC） | 781 | 1347s | 38.0GB |
| 1 帧（固定开销基线） | 1 | 35.7s | 34.8GB |

## 6. 质量问题总结（为什么"效果太差"）

1. **字幕幻觉**：歌手+歌曲语义下模型自造卡拉OK字幕，蒸馏模式下无法用负面词抑制，只能后期裁掉。
2. **细节不足**：480p（832×480）下脸/手/背景都偏软；720p 明显更好（睫毛、皮肤纹理、麦克风网格、发丝更实），但慢 3.4×。
3. **长视频成本与漂移**：30 秒需 22.5 分钟；更长（10 分钟）需 ~8 小时且零显存余量；段间仍有轻微漂移。
4. **多卡帮不上忙**：纯 Ulysses 到 1.51× 饱和，显存还不降。
5. 推测与官方演示的差距来源：官方用真实口播素材 + 720p + fp8/compile + 双卡 CP，我们这套是 40G + int8 + 480p 蒸馏的"够用但不惊艳"配置。

## 7. 代码与文档改动清单（保留）

| 文件 | 改动 | 状态 |
| --- | --- | --- |
| `vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py` | 版本路由、双 LoRA + 按步 mix、fail-fast、`offload_text_encoder`、AVC 进度日志 | 已实测（单卡/多卡/720p/AVC） |
| `vllm_omni/diffusion/models/longcat_video/longcat_video_avatar_transformer.py` | `set_lora_multiplier`、Ulysses SP（切 token/RoPE/条件帧/gather） | 已实测（1/2/4 卡） |
| `examples/offline_inference/longcat_video/end2end.py` | `--mix-steps/--mix-alpha`、去掉硬编码 `model_type` | 已用 |
| `tests/diffusion/models/longcat_video/test_longcat_video_avatar.py` | 7 组版本/mix 单测 | CPU 用例（本机无 torch，未跑 pytest，已用 AST 抽取做行为验证） |
| `scripts/download_longcat_video_avatar_16.sh` | 权重下载（408 行：档位选择 + 续传 + 双校验） | 已跑 |
| `scripts/lc16_smoke_matrix.py` | 实验用用例矩阵（env 驱动） | 已跑 |
| `recipes/meituan-longcat/LongCat-Video-Avatar-1.6.md` | 1.6 recipe（实测量、限制、依赖坑） | 已写 |
| `docs/LongCat-Video-Avatar-1.6-适配评估-2026-11-17.md` | 适配评估（上游核查/权重事实/方案） | 已写 |
| `docs/LongCat-Video-Avatar-1.6-多卡并行可行性-2026-11-18.md` | H3 对照 + SP 可行性 + P0 实测 | 已写 |
| `bench/lc16-a100-20261118/SUMMARY.md` | A100 全部实测记录与产物清单 | 已写 |

## 8. 结论与建议

**结论**：1.6 的工程化接入是成功的（能跑、能多卡、能 720p、数值与 1.5 路径自洽），但在 40G A100 + int8 + 480p 蒸馏这套配置下，**画面质量不足以支撑对外 demo**，长视频与多卡的性价比也有限。

**如果要继续（按性价比排序）**：

1. **先补质量基线**：用官方 `single_example_1.json` + `man.png/man.mp3`（官方素材）在 720p、非蒸馏（50 步、CFG 开）下出一条参考片，再判断"是模型/素材问题还是我们的配置问题"；
2. **720p 常态化**：`offload_text_encoder` 已验证可行，可把它设成 40G 卡的默认；
3. **视频出口后处理**：底部字幕带裁切 / 简单超分，成本最低；
4. **要做长视频**：先把人声分离挪到 GPU 或做缓存（10 分钟音频 47 分钟 → 分钟级），并边生成边落盘（现在 15000 帧 ≈18GB 全在内存）；
5. **要多卡提速**：叠 TP（`QKVParallelLinear`/`RowParallelLinear`，需兼容 int8），纯 Ulysses 已到 1.5× 上限；P1（多说话人 mask）、P2（AVC + KV cache 分片）仍待做；
6. 若质量仍不达标，考虑用官方 `run_demo_avatar_single_audio_to_video.py` 做 oracle 逐帧对比，判断差距来自推理栈还是模型本身。

## 9. 清理与保留

已清理（2026-11-19）：

- 全部实验容器（`lc16*`）已删除，舰队恢复基线（11 台全空，其余为原有 gpustack worker 预留，无我方残留）；
- `/nfs-models/wuhanjisuan894/lc16_work/`（patch、pydeps、合成素材、运行脚本、日志，50MB）**已删除**；
- `/nfs-output/lc16-avatar-20261118/` 下的所有生成视频、对比图、日志、子目录 **已删除**，仅保留用户提供的素材 `asset/image-1794972222627.png`、`asset/music-1794972026988.mp3`。

保留（需人工确认是否删除）：

- `/nfs-models/wuhanjisuan894/models/LongCat-Video-Avatar-1.6`（**52GB**）与 `/nfs-models/wuhanjisuan894/models/LongCat-Video`（**22GB**）权重 —— 属"模型"而非环境，删掉后需重新下载约 20 分钟；如不再需要可执行：

  ```bash
  ssh devm 'rm -rf /nfs-models/wuhanjisuan894/models/LongCat-Video-Avatar-1.6 /nfs-models/wuhanjisuan894/models/LongCat-Video'
  ```

- 仓库内的代码改动与三份文档（见 §7），均未 commit。

## 10. 复现指引

```bash
# 1) 权重（若未删）
bash scripts/download_longcat_video_avatar_16.sh          # 默认 DEST=/nfs-models/wuhanjisuan894/models

# 2) 选一台空闲节点（4 卡 0 MiB）
ssh devm 'bash /root/fleetscan.sh'

# 3) 离线跑（镜像内需补：onnx2torch、librosa<1、audio-separator/pyloudnorm）
python examples/offline_inference/longcat_video/end2end.py \
  --model /nfs-models/wuhanjisuan894/models/LongCat-Video-Avatar-1.6 \
  --base-model-dir /nfs-models/wuhanjisuan894/models/LongCat-Video \
  --image <参考图> --audio <语音> --stage ai2v \
  --mix-steps 4 --mix-alpha 1.0 \
  --output out.mp4

# 4) 多卡（单段 AT2V/AI2V）
#    Omni(..., parallel_config={"ulysses_degree": 2})
```

---

附：本报告所有数字来自 `bench/lc16-a100-20261118/SUMMARY.md` 的实测记录；逐项技术细节见该文件与两份 docs（适配评估、多卡可行性）。
