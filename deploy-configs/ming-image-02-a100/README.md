# Ming-Image-0.2-Design on 2×A100-40G (devm 集群)

> 本目录的部署配置与工具随 Ming-Image-0.2 支持一并提交；涉及的引擎缺陷修复已在
> 同一提交里改到 `vllm_omni/` 源码，不再需要打补丁。

跑通记录见 [`docs/实验报告/vLLM-Omni-Ming-Image-0.2-Design-A100-40G-接入实测.md`](../../docs/实验报告/vLLM-Omni-Ming-Image-0.2-Design-A100-40G-接入实测.md)。

## 目录内容

| 文件 | 作用 |
| --- | --- |
| `ming_image_a100.yaml` | 部署配置：在 `vllm_omni/deploy/ming_image.yaml` 基础上，stage 0 的 `gpu_memory_utilization` 0.55 → 0.95，stage 1 编译粒度 regional → none |
| `ming_image_a100_tp2.yaml` | 同上，但 stage 1 DiT 开 `tensor_parallel_size: 2`。显存有余量但延迟随分辨率反转，见文末 |
| `ming_image_a100_bigres.yaml` | 同上，但 stage 1 开 `vae_use_tiling` + `vae_use_slicing`。**4096² 必须用这个** |
| **`ming_image_a100_recommended.yaml`** | **对外 2048 推荐档**：stage0 TP2 + stage1 **SP2** + **12 步** + 不开 TC + 关 tiling（32 例均 **19.5 s**；预览可改 8 步 → 14.3 s） |
| `ming_image_a100_fast.yaml` | 2 卡加速档：bigres + TeaCache 0.4 + 默认 8 步（28.9 → 16.7 s） |
| **`ming_image_a100_sp2_4k.yaml`** | **4 卡 4K 档**：stage0 TP2 + stage1 **Ulysses SP2** + tiling + TC0.4（4096² 128.3 s） |
| `run_ming02.sh` | 起服务 / 冒烟 / 看日志 / 停容器，并把引擎补丁只读挂进容器 |
| `layer_prompt_example.txt` | 层分解提示词模板（层序/格式的硬约束 + 实测可用的完整例子） |
| `ling_ui_adapter.py` | 让 `ling-ui-design` skill 直接打我们部署的适配层（见文末） |
| `ui_to_page.py` | 拆层 + 自洽校验 + 自动抠素材（替代 skill 的 `get_assets`），供 agent 写 HTML |
| `t2i_rewriter_system_prompt.txt` | 官方 PE（提示词改写）system prompt 原文 |
| `pe_examples.json` | 用该 prompt + MaaS `qwen3.8-flash` 跑出的 4 条 PE 结果（Figma 式 JSON） |
| `pe_ab.py` | PE/原始 × 官方/加速档 的 A/B 脚本，每张算锐度 |

## 两个改动为什么必须做

1. **stage 0 `gpu_memory_utilization: 0.95`** —— stage 0 要背 34 GB 的 `mllm/`
   AR 权重，上游默认 0.55 是按 80 GB 卡算的，40 GB 卡上只有 22.5 GB，加载即 OOM。
2. **stage 1 `diffusion_compile_granularity: none`** —— 上游 `regional` 用
   `fullgraph=True` 编译，而该镜像（vLLM 0.33.0）里 flash-attn varlen 的 ctypes
   `_FuncPtr` 不能被 Dynamo trace，一个不可 trace 的 op 就是硬失败。
   补丁让 `none` 真正生效；换到版本匹配的镜像后应重新试 `regional` 拿吞吐。

## 两个引擎 bug（补丁内容）

- `vllm_omni/diffusion/data.py`：Design 仓没有 `model_index.json`，原代码按根
  `config.json` 的 `model_type` 无条件把管线覆盖成 `MingImagePipeline`
  （Ming-flash-omni 的 imagegen 管线），盖掉部署拓扑声明的
  `MingImageDiffusionPipeline`。两家 thinker hidden（4096 vs 2048）和 DiT
  `out_channels`（384 vs 64）互不兼容，表现为加载阶段
  `proj_in shape mismatch` 和 `384 → 64` 断言失败。
- `vllm_omni/diffusion/models/ming_image/pipeline.py`：`setup_compile()` 忽略
  `diffusion_compile_granularity == "none"`，而通用 diffusion runner 是认这个
  开关的。

两处修改已在仓库 `vllm_omni/` 下按上游形状落地，等提 PR；补丁文件是给
「镜像里装的是另一个 commit」这种情况用的运行时外挂。

## 用法

```bash
# 补丁不落地镜像，用只读 bind mount 外挂（run_ming02.sh 已内置）
bash run_ming02.sh server     # 起服务
bash run_ming02.sh smoke      # 1024²/12 步 冒烟
bash run_ming02.sh logs 80    # 看日志
bash run_ming02.sh stop
```

节点上实际使用的路径是 `/nfs-models/wuhanjisuan894/ming02/`（脚本 + 补丁）与
`/nfs-models/wuhanjisuan894/models/Ming-Image-0.2-Design`（权重）。

## 实测（2×A100-PCIE-40GB，bfloat16，12 步，CFG 1.0，seed 42）

| 分辨率 | 延迟 | stage-0 峰值 | stage-1 峰值 |
| --- | --- | --- | --- |
| 1024×1024（热态） | 4.8 s | 38.0 GiB | 16.9 GiB |
| 2048×2048（官方默认） | 30.4 s | 38.0 GiB | 36.5 GiB |

同 prompt + 同 seed 两次输出 md5 一致。stage 0 常驻 38/40 GiB，`max_num_seqs`
只能保持 1。

## 4 卡怎么用

- **单请求延迟**：4 卡救不了，而且方向随分辨率变。Z-Image DiT 是 `n_heads=30` /
  `ffn_hidden_dim=10240`，`validate_zimage_tp_constraints` 只允许 tp ∈ {1, 2}，
  tp=4 直接抛 `n_heads % tensor_parallel_size`。实测 TP=2（每档 3 次中位数）：

  | 配置 | 1024² | 2048² | stage-1 单卡峰值 |
  | --- | --- | --- | --- |
  | 2 卡 | **4.7 s** | 25.3 s | 36.5 GiB |
  | 4 卡 TP2 | 5.1 s | **22.6 s** | 32.7 GiB |

  即 **1024² 慢 8.5%、2048² 快 10.7%** —— A100-PCIE 无 NVLink，TP 的 all-reduce 走
  PCIe，小分辨率下通信开销盖过算力收益。TP=2 真正的价值是省显存（−3.8 GiB）。

  ⚠️ 测这类对比**必须先对目标形状预热再取多次中位数**：2048² 首跑要付约 +5 s 的
  形状特化开销，冷启动量级足以把 10% 的差异盖掉（我一开始就被这坑到，得出过
  「TP1/TP2 都是 30.4 s」的错误结论）。
- **吞吐**：拆两个完整副本（各 2 卡）→ **1.99×**，单请求延迟不变。
  实测两张 2048²：单副本串行 51.3 s（25.6 s/张）vs 两副本并行 25.8 s（12.9 s/张）。
  注意两副本常驻时 stage-1 峰值到 **39.3 / 40 GiB**，2048² 已贴上限。

```bash
# 副本 A：宿主卡 0,1
NAME=mingrepA PORT=8091 GPUS=0,1 bash run_ming02.sh server
# 副本 B：宿主卡 2,3 —— 注意 yaml 里的 devices 仍是容器内编号 "0"/"1"
NAME=mingrepB PORT=8093 GPUS=2,3 bash run_ming02.sh server
```

`--gpus "device=2,3"` 会把宿主 2/3 重映射为容器内 0/1；yaml 若照写 `"2"`/`"3"`
会以 `NVMLError_InvalidArgument` 起不来。

## 层分解（另一个仓）

`inclusionAI/Ming-Image-0.1-Design-Layer`（65.19 GB）用同一套配置即可，管线类别由
补丁按 `transformer/config.json` 的 `alignment_padding_mode: learned` +
`multi_frame_output: true` 自动判别为 `MingImageLayeredDiffusionPipeline`，无需另改代码。
请求要带参考图 + `extra_body.num_layers` + `guidance_scale: 2.0`。

## 接 `ling-ui-design` skill

skill 只认 Novita 那套 OpenAI 风格接口（`/images/generations`、`/images/edits`），
我们的 `/v1/images/edits` 又喂不进 Ming-Image 的 `img2img` 槽位（500）。
`ling_ui_adapter.py` 在中间做翻译，内部走可用的 `/v1/chat/completions`：

```bash
# 在跑着 vLLM 的容器里起适配层（容器内有 fastapi/uvicorn/requests）
docker exec -d <容器> bash -c "cd /nfs-models/wuhanjisuan894/ming02 && \
  UPSTREAM_DESIGN=http://127.0.0.1:8093 UPSTREAM_LAYER=http://127.0.0.1:8091 \
  MODEL_DESIGN=/nfs-models/wuhanjisuan894/models/Ming-Image-0.2-Design \
  MODEL_LAYER=/nfs-models/wuhanjisuan894/models/Ming-Image-0.1-Design-Layer \
  ADAPTER_PORT=8090 python3 ling_ui_adapter.py"

# skill 侧只改一个变量
export LING_UI_DESIGN_API_BASE=http://<gpu5>:8090/v1
export LING_UI_DESIGN_API_KEY=local-noauth
```

适配层做了四件必要的事：模型 ID 映射、字段翻译（`num_layers`/`size`）、
**丢掉引擎返回的第 0 张合成图**（skill 期望正好 `num_layers` 张，多一张角色全错位）、
`size=auto` 时长边压到 1024（2K + 4 层在 40G 上 OOM）。

⚠️ **`use_pe` 没实现**：skill 默认提示词靠服务端 PE 改写具体。忽略 `use_pe` 时，
默认四层提示词会产出**全空的背景层**，四层叠回原图误差 142/255；
把每层写到具体元素后误差降到 **1.2/255**。所以要么给 skill 传 `--no-pe` + 写细的
`--prompt-file`，要么在服务端补一个 VLM 改写步骤。

## 设计稿 → 可交互页面（agent 自己当 PE）

`use_pe`（提示词改写）和 `get_assets`（素材抽取）都是 VLM 的活，agent 自己就能做，
不必在服务端实现 —— 实跑记录见实验报告 §11。脚本化版本：

```bash
python3 ui_to_page.py \
  --image design.png --prompt layer_prompt.txt --outdir out/ \
  --endpoint http://127.0.0.1:8091 \
  --model /nfs-models/wuhanjisuan894/models/Ming-Image-0.1-Design-Layer --layers 4
```

它输出 `layer_*.png`（RGBA）、`assets/icon_*.png`、`manifest.json`，并做**自洽校验**：
四层按 alpha 叠回去与合成图的误差，**>3/255 就说明层序或提示词写错了**。
实测合格档 1.05/255，素材 3 个。

## 大分辨率（4096²）

| 分辨率 | VAE tiling | 结果 | 耗时 | stage-1 峰值 |
| --- | --- | --- | --- | --- |
| 2048² | 关 | OK | 25.3 s | 37.3 GiB |
| 2048² | 开 | OK | 29.3 s | ≤26.6 GiB |
| 4096² | 关 | **OOM** | 207.7 s 后失败 | 爆 |
| 4096² | 开 | **OK** | **220.3 s** | 26.6 GiB |

- **4096² 必须开 `vae_use_tiling`**：不开时 DiT 12 步能跑完，是**进入 VAE 解码才 OOM**，
  白等 3.5 分钟。用 `ming_image_a100_bigres.yaml`。
- tiling 代价是延迟 +16%（2048² 25.3 → 29.3 s），换约 10 GiB 显存；
  2048² 显存够时别开，上 4096² 必须开。
- 4096² 是真细节（1:1 能看清叶脉/纸纹），不是拉伸放大；但模型会**重新构图**，
  同一 prompt 换分辨率构图会变，做对比实验要固定尺寸。
- ⚠️ 请求必须走 `/v1/chat/completions`（或经 `ling_ui_adapter.py`）。
  **原生 `/v1/images/generations` 对 Ming-Image 不可用**：没给 stage-0 拼 image-query
  token，报 `prompt is shorter than its image-query suffix`，而且会**把整个实例打挂**。

## 优化空间（实测，详见报告 §13）

2048²、seed 42、两次预热 + 两次取最小：

| 配置 | 延迟 | 相对基线 | 画质 SSIM |
| --- | --- | --- | --- |
| 12 步无缓存（基线） | 28.9 s | — | 1.000 |
| **8 步无缓存** | **21.7 s** | **−25%** | **0.970** |
| 12 步 + TeaCache 0.4 | 24.2 s | −16% | 0.953 |
| 8 步 + TeaCache 0.4 | **16.7 s** | **−42%** | ~0.94 |
| 弃：12 步 + TeaCache 0.6 | 19.1 s | −34% | 0.915 |

**第一个坑：TeaCache 默认阈值对这个模型完全无效。** 日志显示已挂载
（`TeaCache applied ... rel_l1_thresh=0.2`）但零跳步、零收益 —— Ming-Image-0.2 是
12 步 DMD 蒸馏模型，相邻步的 L1 距离全程超过 0.2。必须提到 **0.4 起步**才有收益。

**第二个坑：序列并行走不通。** `ming_image/` 与 `z_image/` 的 DiT 都没接
ulysses/ring（grep 零命中），composable_parallel 里 `sp_ulysses`/`sp_ring` 也仍是
reserved。多卡只剩 TP，而 TP 在 1024² 反而更慢。

`torch.compile` 是本应最大的一块，但被镜像的 vLLM 0.33.0 堵住（flash-attn varlen 的
ctypes `_FuncPtr` 无法 dynamo trace），换匹配构建后应首先重试。

## 多卡线性度（实测，详见报告 §15）

2048²、12 步、同 seed、带 VAE tiling：

| GPU | 拓扑 | 1024² | 2048² | 相对 2 卡 |
| --- | --- | --- | --- | --- |
| 2 | stage0 TP1 + stage1 TP1 | 5.8 s | 28.9 s | — |
| 3 | stage0 TP1 + stage1 TP2 | 6.2 s | 26.5 s | −8.3% |
| 4 | stage0 TP2 + stage1 TP2 | 5.3 s | 23.8 s | −17.6% |

**2 卡→4 卡只有 1.22×（并行效率 ~22%），不线性，更不是「耗时减半」。**
只有 DiT 吃并行、A100-PCIE 无 NVLink、connector 每卡复制，是三个原因。

**想要 4 卡翻倍就去拆副本**：2 卡 × 2 副本实测吞吐 **1.99×**，单请求延迟不变。

## 最优档（全部叠加）

4 卡 + 8 步 + TeaCache 0.4：

| 分辨率 | 基线 | 最优档 | 提升 |
| --- | --- | --- | --- |
| 1024² | 5.8 s | **3.5 s** | −40% |
| 2048² | 28.9 s | **14.2 s** | **−51%** |

## 其他手段的可否（通读 docs 后）

| 手段 | 结论 |
| --- | --- |
| `cfg_parallel` | **只在 CFG>1 有用** —— t2i 用不上，但**层分解用 CFG 2.0 有双分支，可望接近 2×**，未测 |
| `vae_patch_parallel_size` | 未测，2048²/4096² 的 VAE 解码是大头，有空间 |
| `cache_dit`（DBCache/TaylorSeer） | ❌ 需模型声明 `_cache_dit_adapter_config`，`z_image/`、`ming_image/` 都没声明 |
| `sequence_parallel`（ulysses） | ✅ **可用且比 TP 快 18%**（实现在共享 attention 层，非模型代码） |
| `skip_softmax` / `fastvideo_vsa` / `sage_attn` | ❌ 面向视频稀疏/量化注意力 |
| `quantization`（DiT FP8） | 未做，能省 ~6 GB 也可能提速 |

## Ulysses 序列并行（比 TP 快）

SP 实现在共享 attention 层（`attention/layer.py`），模型侧不用改。stage 里写：

```yaml
    tensor_parallel_size: 1
    devices: "2,3"
    parallel_config:
      ulysses_degree: 2
```

日志会打印 `Applying sequence parallelism to MingImageTransformer2DModel (sp_size=2, ulysses=2)`。

2048²、均开 TC0.4：

| stage1 并行 | 12 步 | 8 步 | stage1 单卡显存 |
| --- | --- | --- | --- |
| TP2 | 24.2 s | 14.2 s | 12.7 GiB |
| **Ulysses SP2** | **19.8 s** | 14.3 s | 19.4 GiB |

**要快用 SP，要省显存用 TP** —— 两者在这个模型上是相反权衡。

## 4 卡上 4096²

| 配置 | 4096² 12 步 | 相对 2 卡 | stage1 单卡 |
| --- | --- | --- | --- |
| 2 卡无 SP 无缓存 | 220.3 s | — | 26.6 GiB |
| **4 卡 SP2 + TC0.4** | **128.3 s** | **−42%** | 28.7 GiB |

⚠️ **4096² 不能用 8 步**：同配置 8 步（94.7 s）会出现硬边矩形、右侧糊化、文字乱码；
12 步干净无接缝。减步数只在 1024²/2048² 安全。

## 官方推荐分辨率（4096 **不在**其中）

官方 model card「Recommended settings」：

- 默认 **2048×2048**；2K 级 **2560×1440** / **2432×1824** / **1664×2496**；快出图 **1024×1024**
- Steps 12、CFG 1.0、BF16、**单卡 80 GiB**（官方验证配置）
- 原文：*the code selects an internal 1024- or 2048-level aspect-ratio bucket;
  arbitrary requested dimensions may receive a final resize*

**我们的实现没有 bucket**，按请求尺寸原生生成。实测四档输出尺寸精确一致：

| 请求 | 输出 | 12 步耗时（4卡SP2+TC0.4） |
| --- | --- | --- |
| 2048×2048 | (2048, 2048) | 19.8 s |
| 2560×1440 | (2560, 1440) | 16.5 s |
| 2432×1824 | (2432, 1824) | 21.0 s |
| 1664×2496 | (1664, 2496) | 19.9 s |

**4096 属于超纲但可用**：已验证是原生（同 seed 下与 2048 构图 SSIM 仅 0.757，
高频细节是 2048 放大的 2.76×），代价是**不能用 8 步**（12 步干净）。

## 与 MiniMax-H3-Image 的 32 例全量对比（结论）

同一套 32 例（`bench/h3i-lora-kook/cases.py`）、同 seed、都 2048×2048：

| 类别 | Ming 均 | H3 均 | 谁更好 |
| --- | --- | --- | --- |
| portrait(6) | 15.6 s | 11.4 s | Ming 略优（更自然） |
| style(6) | 15.5 s | 11.1 s | 风格化 Ming / 照片风 H3 |
| text(7) | 14.9 s | 11.0 s | 基本平手，H3 略占（`mc²`） |
| product(4) | 15.3 s | 10.8 s | Ming 像成品广告 / H3 像产品摄影 |
| scene(4) | 15.5 s | 11.1 s | **H3 明显更好** |
| other(5) | 15.1 s | 10.1 s | H3 占优（动态/微距/图表） |
| 合计 | **15.3 s** | **11.0 s** | — |

**要设计稿/成品版面 → Ming；要照片/渲染真实感 → H3；两者文字都不能直接信。**
并排图：`docs/实验报告/附件/ming-image-02/vs-h3image/sheet_*.png`

## 提示词增强（PE）与「虚化」

官方要求先跑 **PE**（`infer.py` 之外的前处理）：把短提示词改写成 Figma 式 JSON
（`canvas_settings` + `layers`，带归一化坐标与 hex 色值）。system prompt 原文见
`t2i_rewriter_system_prompt.txt`，官方推荐 `Ling-3.0-flash-VL` / `qwen3.8-27B`；
我们用 MaaS 的 `qwen3.8-flash` 替代，4/4 产出合规 JSON（见 `pe_examples.json`）。

**「虚化」已定位（同 prompt 三配置 A/B，见报告 §21）**：

| 配置 | 平均锐度 | 耗时 |
| --- | --- | --- |
| 官方 12 步无缓存 | 11.5 | 20.0 s |
| PE + 官方 12 步 | 11.5 | 19.9 s |
| **加速档 8 步 + TC0.4** | **10.4** | **13.8 s** |
| H3-Image（对照） | 21.2 | — |

**加速档只掉 10% 锐度、省 30% 耗时 → 虚化不是配置造成的，是模型风格**（偏印刷/设计稿，
不是照片）。与 H3 的差距在官方配置下依然存在。

⚠️ 指标口径：Laplacian 能量分不清「真实细节」和「胶片颗粒」，H3 的高分部分来自背景颗粒，
所以只能说「Ming 更平滑」，不能直接说「更糊」。

**PE 的价值在「照规格实现」而非「变锐」**：图表柱高从错的比例变成正确的 12/34/56，
海报标题从贴左上变成按 JSON 坐标居中。结构化内容**必须跑 PE**。

官方另外两条要注意：

- 步数/CFG 按任务分：t2i 12 步 CFG 1.0；layer-decompose 12 步 CFG 2.0
- **透明背景用固定前缀**（整句照抄）：`RGBA, 4-channel, transparent background`、
  `isolated subject, alpha matte, no background`、`带透明通道，4通道RGBA图像` 等

## ⚠️ 已知坑：stage1 TP × TeaCache = 重影

同一 prompt / seed 四路对照（报告 §22）：

| 配置 | 结果 |
| --- | --- |
| 2 卡 TP1 / 12 步 / 无 TC | 干净 |
| 4 卡 **SP2** / 8 步 / TC0.4 | **干净** |
| 3 卡 **TP2** / 12 步 / 无 TC | 干净 |
| 4 卡 **TP2+TP2** / 8 步 / TC0.4 | **严重双影** |

**TeaCache 只能配 SP，不要配 TP。** 推测是 TP 下各 rank 在自己切片上独立算跳步判据、
判据不一致导致残差复用错位（未逐行验证，但组合已实测钉死）。

另外：**Laplacian 锐度指标测不出双影**（四张都在 19.9–21.6），伪影必须人眼看图。

## Layer（层分解）方案：接口、层数、返回形状

层分解不是另一个接口，而是**同一个两阶段管线换成 Layer 权重**。判定完全来自
`transformer/config.json`：

| 字段组合 | 判定 | 输出帧数 |
| --- | --- | --- |
| `alignment_padding_mode="learned"` + `multi_frame_output=true` | `MingImageLayeredDiffusionPipeline` | `num_layers + 1` |
| `alignment_padding_mode="zero_masked"` + `multi_frame_output=false` | `MingImageDiffusionPipeline` | 固定 1 |

两个字段都不匹配时 pipeline 直接报错并打印实际值，不会静默降级。

### 接口协议（两层）

**A. 业务对接层（OpenAI 图像风格，推荐）** —— `ling_ui_adapter.py`

| 路由 | 方法 | 用途 |
| --- | --- | --- |
| `POST /v1/images/generations` | JSON | 文生图（Design 权重） |
| `POST /v1/images/edits` | multipart：`model, prompt, size, image[], n, num_layers, num_inference_steps, seed` | 层分解（Layer 权重） |

响应 `{"data": [{"b64_json": "..."}, ...]}`，**数组长度 = 图层数 N**，每项一张 RGBA 透明 PNG。

**B. 引擎原生层** —— `POST /v1/chat/completions`

```text
modalities: ["image"]
extra_body: {height, width, num_inference_steps, guidance_scale, seed, num_layers, image}
```

`choices[0].message.content` 是**数组**，每项 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`。
**顺序：第 1 项是重构出的合成图，之后 N 项才是图层。**

### 图层数量谁决定

客户端。三个来源，优先级从高到低：

1. prompt 里声明 `number of layers: 6`（适配器用正则优先采用，这是官方 skill 的约定）
2. 请求参数 `num_layers`
3. 默认值：引擎 `extra_args.get("num_layers", 1)`；适配器 `int(layers or 4)`

底层就一句 `self._num_frames_per_prompt = num_layers + 1` —— **一次前向出 N+1 帧**，
不是调 N 次。透明通道来自 RGBA VAE（`input_channels=4`），不是后期抠图。

⚠️ 两个约束：

- **Design（非 Layer）权重只支持 1 帧**，传 `num_layers != 1` 会报
  `Ming-Image Design supports exactly one output frame.`
- Layer 任务用 **CFG 2.0**（t2i 是 1.0）、12 步；这两个值别混用。

### 为什么适配器会丢掉第一张

`ling-ui-design` 的 `decompose_layers.py` 把返回的全部图片当图层，并校验
`len == args.layers`；多出合成图会让 Layer 1 变成合成图，text/image/container/background
**角色整体错位**。所以适配器 `drop_first=True` 去掉第 0 帧（见文件内注释）。
引擎原生接口不做这个裁剪，合成图会一起返回。

### 版本现状：**当前锁定 0.1-Layer，0.2-Layer 待发布**

Ming-Image-0.2 只有 Design 版，官方 Layer 仍指向 `Ming-Image-0.1-Design-Layer`（65 GB）。
所以层分解链路目前是「**0.2-Design 出草稿 + 0.1-Layer 拆层**」，需要两个模型实例。

**好消息：代码里没有版本硬编码**，Layer 判定只看上面那两个 config 字段。所以 0.2-Layer
发布后，只要契约不变，**不需要改 `vllm_omni/` 的代码**，改 yaml 里的 checkpoint 路径即可。

0.2-Layer 落地时的检查清单：

1. `transformer/config.json` 仍是 `alignment_padding_mode="learned"` + `multi_frame_output=true`
   —— 判定就靠这两个字段，变了就要动分类器
   （`vllm_omni/diffusion/data.py` 的 `_resolve_ming_pipeline_class`）。
2. `mlp/config.json` 仍含 4 个 marker（`use_vlm_directvlm_condition`、
   `use_learnable_token_condition`、`selected_hidden_states_layers`、`diffusion_inner_dim`）
   —— 否则会被误判回 flash-omni 分支，加载时报 `proj_in` 形状不匹配。
3. 起实例后日志应出现 `MingImageLayeredDiffusionPipeline`；传 `num_layers=4` 应拿到 **5 帧**。
4. 用 `ui_to_page.py` 的重组自洽校验复测：**重组误差 < 2/255**、输出为 RGBA 且有 alpha。
5. 用 `download_ming_image_02.sh` 拉权重（`REPO`/`SUBDIR`/`SLUG` 可参数化，带 size+sha256 校验）。

### 层数怎么规划

层数不是越多越好：超过内容实际的分组数时模型会硬拆（例如把纯色背景拆成两层），
重组误差反而上升。建议**由 PE 先规划层结构，再把层数写进 prompt**，而不是让调用方随手传：

| 内容 | 建议层数 |
| --- | --- |
| 纯海报 / 单主体 | 2–3（主体 + 背景） |
| UI 稿 / 卡片 | 4–6（文字 / 图标 / 卡片底 / 页面底） |
| 复杂信息图 | 6 层左右，超出的入合成图 |

实测参考：3 / 4 / 6 层均验证通过；4 层重组误差 1.05–1.21/255，
文字层 98.2% 透明、对象层 94.3%，单次层分解 2048²/12 步约 24.4 s。

## ⚠️ TeaCache 不要用（§25 单因子实验）

4 台配置 × 同 4 条 prompt × 2048² × 1:1 目视：

| 组 | 步数 | TC | tiling | 文字/柱体 | 手部 |
| --- | --- | --- | --- | --- | --- |
| A | 12 | 关 | 关 | ✅ | ✅ |
| B | **8** | 关 | 关 | ✅ | ✅ |
| C | 12 | **0.4** | 关 | ✅ | ❌ 多指/悬空指甲 |
| D | 8 | 0.4 | 关 | ❌ **重影** | ❌ |
| E | 8 | 0.4 | 开 | ❌ 同 D | ❌ |

**结论**：8 步本身安全；TC 会牺牲解剖细节（12 步也出问题），
**8 步 + TC 还会叠加高频重影**；**tiling 与伪影无关**（D ≡ E）。
TC 只省约 20%，不划算 → 推荐档已去掉 `cache_backend` 与 `vae_use_tiling`。

## 8 步用在哪、不能用在哪（§26 实测）

| 场景 | 建议 | 依据 |
| --- | --- | --- |
| 一般设计稿/海报（人工复核） | 8 步（14.3 s） | 32 例大部分干净 |
| **含人物 / 解剖主体** | **12 步** | 8 步在 o03 出现「第二颗头」，12 步正常 |
| **含公式/上标/小字密集** | **12 步 + 提示词写 Unicode 上标** | `E=mc^2` 会被画成 `mc^Q`(8步)/`mc^02`(12步)；改成 `E=mc²` 后 12 步正确、8 步仍有重复幽灵 |

**提示词规则**：别用 ASCII 记法（`^2`/`x_1`/`sqrt()`），直接给 Unicode（`²`/`₁`/`√`）；
用文字描述符号位置实测更差。

## 8 步 vs 12 步（32 例全量，§27）

| 类别 | 8 步 | 12 步 |
| --- | --- | --- |
| portrait | 15.3 s | 19.8 s |
| style | 14.3 s | 19.6 s |
| text | 13.9 s | 19.2 s |
| product | 14.0 s | 19.4 s |
| scene | 14.4 s | 19.8 s |
| other | 14.0 s | 19.4 s |
| **合计** | **14.3 s** | **19.5 s（+36%）** |

- **对外默认 12 步**（官方步数）：o03 的「双头」被修好，文字/人物更稳；
  仍比 2 卡官方配置 28.9 s 快 33%。
- 8 步仅用于预览/批量草稿：人物类可能多头、公式类更糊。
- t06 的公式两档都错（`mc^Q` / `mc^02`）—— 根因是提示词写了 ASCII `^2`，需改 `mc²`。

## 手部是 Ming-Image 的能力短板（§28）

12 步、换 seed、加「五指解剖正确」三种尝试全部失败：

| 尝试 | 结果 |
| --- | --- |
| 原 prompt seed42 | 指头归属混乱、多一片指甲 |
| 换 seed43 | **悬空手指**（无手掌连接） |
| 加「exactly five fingers」 | **9~10 根手指**（反向恶化） |
| H3-Image 同 prompt | 解剖成立 |

**结论**：不是步数/seed/提示词能解决的。手/人像主体请改用 H3-Image；
必须用 Ming 时让手小或被遮挡，且**提示词别写 "five fingers"**（会画更多）。
脸部（雀斑/皱纹/身份）Ming 反而更好，手部明显弱。
