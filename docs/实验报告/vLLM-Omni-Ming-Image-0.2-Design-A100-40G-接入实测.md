# vLLM-Omni Ming-Image-0.2-Design 接入实测（2×A100-40G / devm 集群）

> **证据图未入库**：本文引用的并排图/1:1 裁切共约 75 MB，保留在
> `/nfs-models/wuhanjisuan894/ming02/`（`suite/`、`diag/`、`diag2/`、`peab/`、`ui/`）。
> 正文里的相对路径用于说明文件名与对应关系，仓库内不含这些二进制文件。

日期：2026-11-29
模型：`inclusionAI/Ming-Image-0.2-Design`（ModelScope，52.90 GB / 41 文件）
镜像：`vllm-omni:arm64-a100-latest`（vLLM 0.33.0，vLLM-Omni 0.1.dev0）
节点：`dev-gpustack-a100-0005`（gpu5），2×A100-PCIE-40GB 跑推理，下载在 `devm` 管理节点

## 结论

**能跑，且官方默认 2048×2048 档在单卡 40G 上也跑得通。** 前提是先补两个引擎 bug ——
不补的话服务连起都起不来（不是性能问题，是加载阶段直接报错退出）。

- 权重：已下到 `/nfs-models/wuhanjisuan894/models/Ming-Image-0.2-Design`，35 文件 / 52.88 GB，
  逐文件 **字节数 + sha256** 全部与 ModelScope manifest 一致。
- 0.2 不需要新写模型代码。它与 0.1-Design **逐 tensor 同构**，走的还是 0.1 那套
  `MingImageDiffusionPipeline`。
- 40G 卡上要改两处部署参数（`gpu_memory_utilization` 0.55 → 0.95、编译粒度 → `none`）。

## 1. 0.2 与 0.1 是不是同一套架构

先做了三层比对，结论是 0.2 属于「同架构续版」，引擎侧零改动即可加载：

| 比对项 | 结果 |
| --- | --- |
| 文件清单 | 35 个权重/配置文件，**数量与字节数完全一致**；只多出 `assets/` 模型卡 webp |
| `mllm/model.safetensors.index.json` | 15283 tensors / 7 分片 / `total_size` 34002250752 —— 两边一致 |
| `transformer/diffusion_pytorch_model...index.json` | 519 tensors / 5 分片 / 12309802112 —— 两边一致 |
| `connector/model.safetensors.index.json` | 338 tensors / 2 分片 / 6174857216 —— 两边一致 |
| 全部 tensor 形状（HTTP Range 读 safetensors 头） | 865 个 tensor 的 shape **零差异** |
| `config.json` / `transformer` / `vae` / `connector` / `mlp` / `scheduler` 配置 | 逐字段零差异 |

真正变的只有训练得到的数值（step9000 DMD 蒸馏权重）、model card 和 `assets/`。

> 方法论提醒：**「文件大小一致」不等于「张量形状一致」。** 一开始只比了根 `config.json`
> 和文件字节数，差点得出「直接能跑」的错误结论；后来用 Range 请求把两版 safetensors
> 的 header 全量拉下来逐 tensor 比形状，才把这条钉死。

## 2. 权重下载

脚本：`deploy-configs/ming-image-02-a100/download_ming_image_02.sh`（沿用 `download_qwen_image_21.sh` 的
ModelScope 裸 HTTP + curl 并发 + 断点续传 + 逐文件自检套路；不依赖 pip 包）。

- 默认 35 文件 / 52.88 GB，`ASSETS=1` 再带上 6 个 webp 展示图。
- 实测 devm 上稳定 **~170 MB/s**，52.88 GB 约 6 分钟；中途遇到 3 次
  `curl: (28) Operation too slow` 和 1 次 `curl: (56) SSL_read reset`，
  全部由按字节数判定的重试循环续传成功，最终 sha256 全绿。
- 落盘与校验：`本地 52.88 GB / 计划 52.88 GB`，`✓ 全部 sha256 与 manifest 一致`。

## 3. 引擎侧的两个 bug（必须修，否则起不来）

### 3.1 管线判别错误：Design 被派到 Ming-flash-omni 的 imagegen 管线

现象（第一次起服务，用原始权重）：

```text
ERROR [condition_encoder.py:250] mlp/proj_in.weight shape mismatch:
      checkpoint=(1536, 2048), module=(1536, 4096)
ERROR [condition_encoder.py:274] proj_in/proj_out NOT fully loaded; diffusion conditioning will be garbage.
AssertionError: Attempted to load weight (torch.Size([384])) into parameter (torch.Size([64]))
→ RuntimeError: Orchestrator initialization failed
```text

根因在 `vllm_omni/diffusion/data.py`：Design 仓没有 `model_index.json`，
`enrich_config()` 走进 `except FileNotFoundError` 分支，按根 `config.json` 的
`model_type == "bailingmm_moe_v2_lite"` **无条件**把 `self.model_class_name`
覆盖成 `MingImagePipeline`（Ming-flash-omni-2.0 的 imagegen 管线），
盖掉了部署拓扑里声明的 `MingImageDiffusionPipeline`。

两家的张量形状互不兼容，所以这是硬失败：

| | Ming-flash-omni-2.0 | Ming-Image-*-Design/Layer |
| --- | --- | --- |
| thinker hidden | 4096 | 2048 |
| `proj_in` | (1536, 4096) | (1536, 2048) |
| DiT `out_channels` | 384 | 64（RGBA） |

顺带确认这不是 0.2 引入的问题：在 0.1 适配那次提交（#8021, 71125f80a）里，
这条分支同样是裸覆盖，0.1 也会被误派。判别靠 `mlp/config.json`——
只有 Design/Layer 会带 `use_vlm_directvlm_condition` /
`use_learnable_token_condition` / `selected_hidden_states_layers` /
`diffusion_inner_dim` 这套直连 VLM + 可学习 query 的契约，flash-omni 那份只有
`dit_type: zimage`。

修法（`data.py`，见补丁）：

1. 显式选择优先 —— 只在 `model_class_name is None` 时才推断（与相邻的
   nextstep/s2v 分支保持一致）；
2. 推断时读 `mlp/config.json` 区分 Design / Layered / flash-omni；
3. Design 分支要加载**真实的** `transformer/config.json`（
   `_load_component_transformer_config()`），不能用空 `TransformerConfig()` ——
   `MingImageDiffusionPipeline._validate_variant_config` 要读
   `_class_name` / `alignment_padding_mode` / `multi_frame_output`，
   否则第二步会换成 `ValueError: ... must preserve the vendor _class_name=... got None`。

A/B 对照（同一台机器、同一份权重、只切补丁）：

```text
补丁前：resolve_model_class_name -> MingImagePipeline
补丁后：resolve_model_class_name -> MingImageDiffusionPipeline
```bash

### 3.2 编译逃生开关被忽略：`granularity: none` 关不掉编译

补完 3.1 后，扩散 stage 加载成功但**首次 warmup** 挂在 torch.compile：

```text
torch._dynamo.exc.Unsupported: call to a callable object with no traceable __call__
  Developer debug context: object=<_FuncPtr object at 0xfffe1a4bfb90>
  from user code: z_image_transformer.py:512 self.attention(...)
                  → attention/backends/flash_attn.py:843 forward_cuda
```text

`MingImageDiffusionPipeline.setup_compile()` 无条件调
`regionally_compile(..., fullgraph=True)`，完全忽略
`diffusion_compile_granularity == "none"` —— 而通用的
`diffusion_model_runner` 是认这个开关的。`fullgraph=True` 下任何一个不可 trace
的 op 都是硬失败（不是 graph break），这个镜像里 flash-attn varlen 的
ctypes `_FuncPtr` 正好踩中。

修法：`setup_compile()` 支持 `none`（关编译、`_uses_cudagraph_trees=False`）/
`full`（整模块 compile）/ `regional`（原行为），与通用 runner 语义对齐。
这是 vLLM 0.33.0 与该 omni 版本不匹配导致的，换到匹配的 vLLM 构建后
应当可以重新开回 `regional` 拿吞吐。

## 4. 部署参数（40G 卡）

`vllm_omni/deploy/ming_image.yaml` 的 stage 0 是
`gpu_memory_utilization: 0.55` —— 按 80 GB 卡算的。stage 0 要背 34 GB 的
`mllm/` AR 权重，40 GB 卡上 0.55 只有 22.5 GB，**必然 OOM**，实测提到
`0.95`（≈38.9 GiB）后可加载。

本仓版本见 `deploy-configs/ming-image-02-a100/ming_image_a100.yaml`。

## 5. 实测数据

2×A100-PCIE-40GB、bfloat16、12 步、CFG 1.0、seed 42、`max_num_seqs: 1`：

| 分辨率 | 延迟 | 产物 | stage-0 峰值 | stage-1 峰值 |
| --- | --- | --- | --- | --- |
| 1024×1024（首次） | 7.3 s | 745 KB RGBA | 38.0 GiB | 16.9 GiB |
| 1024×1024（热态） | 4.8 s | 433 KB RGBA | 38.0 GiB | 16.9 GiB |
| 2048×2048（官方默认档） | 30.4 s | 3.6 MB RGBA | 38.0 GiB | 36.5 GiB |

- **确定性**：同 prompt + 同 seed 连打两次，输出 **md5 完全一致**
  （`de346e3d...`），RNG 对齐没问题。
- 输出通道：RGBA 四通道，与 checkpoint 的 Qwen-Image VAE（`input_channels: 4`）一致。
- 显存余量：stage 0 常驻 ~38/40 GiB，几乎没有余量，`max_num_seqs` 只能保持 1；
  stage 1 在 1024² 很宽松，2048² 时到 36.5 GiB，接近上限。

出图见 `附件/ming-image-02/`：

- `ming02_warm_1024x1024.png` —— 1024² 热态
- `ming02_2k_2048x2048.png` —— 2048²，文字 "BOTANICAL STUDIES" 渲染清晰

质量观察：短提示（如 `A clean editorial botanical poster`）文字会出现乱码，
换成带明确排版与文案的结构化提示后文字正常 —— 与官方 model card 的说法一致
（推荐 Figma 式结构化提示词 + 提示词改写模型 Ling-3.0-flash-VL / qwen3.8-27B）。
2K 那张里 "Volume One" 重复了一次，属模型对该提示的服从性偏差，不是引擎模板重复
（已核对镜像与本仓的 `stage_input_processors/ming_image.py`、`processors/ming.py`
一致，只差一处无关的类型标注）。

## 6. 复现

```bash
# 1) 下权重（devm）
tmux new -s dl_ming02 -d 'bash /root/download_ming_image_02.sh'
tail -f /nfs-models/wuhanjisuan894/dl_ming_image_02.log

# 2) 起服务（任意空闲计算节点，需两张卡）
bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh server

# 3) 冒烟
M=/nfs-models/wuhanjisuan894/models/Ming-Image-0.2-Design \
  bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh smoke

# 4) 停
bash /nfs-models/wuhanjisuan894/ming02/run_ming02.sh stop
```text

引擎补丁：`deploy-configs/ming-image-02-a100/ming-image-02-engine.patch`
（相对镜像内 `dist-packages/vllm_omni` 的 `-p1` 补丁；调试期以只读 bind mount
外挂到容器，镜像本身不动。本仓 `vllm_omni/` 下已按上游形状落同一份修改）。

回归测试：`tests/model_executor/models/ming_image/test_config_and_pipeline.py`
新增 `test_resolve_ming_pipeline_class` 等 6 个用例（Design / Layered /
flash-omni / 不可识别 四类判别 + `resolve_model_class_name` 端到端），
在容器内对打好补丁的运行环境 **6 passed**。

## 8. 4 卡能不能更快（补充实测）

结论：**4 卡不能缩短单请求延迟，但能把吞吐翻倍。** 推荐「两副本 × 2 卡」，不建议堆 TP。

### 8.1 为什么 DiT 开不了 TP=4

`Z-Image` 的 `validate_zimage_tp_constraints` 要求 tp 同时整除 `n_heads` 与
`ffn_hidden_dim`。该 DiT 是 `n_heads=30`、`ffn_hidden_dim=10240`，所以
**tp 只允许 {1, 2}**：tp=4 抛 `n_heads % tensor_parallel_size`，tp=3 抛
`ffn_hidden_dim % ...`（见 `tests/diffusion/models/z_image/test_zimage_tp_constraints.py`）。
想用 4 卡做单请求加速，这条路在模型结构上就是堵死的。

### 8.2 实测 TP=2：2048² 略快，1024² 反而更慢

同提示词、12 步、seed 42、每档 3 次取中位数（区间都只有 ±0.2 s，很稳）：

| 配置 | 1024² | 2048² | stage-1 单卡峰值（2048²） |
| --- | --- | --- | --- |
| 2 卡（stage0 1 + stage1 1） | **4.7 s** | 25.3 s | 36.5 GiB |
| 4 卡（stage0 1 + stage1 TP2） | 5.1 s | **22.6 s** | 32.7 GiB |
| 差异 | **+8.5%（更慢）** | **−10.7%（略快）** | −3.8 GiB |

**所以「4 卡更快」这个说法只在小分辨率之外、且只看单请求时勉强成立。**
1024² 上 TP 的通信开销盖过算力收益（4096 个 token 的 DiT 步进本来就只要 0.33 s/步），
反而慢 8.5%；只有到 2048²（16384 个 token）才拿回 10.7%。

> 踩坑记录：早先有一组数据是 TP1/TP2 在 2048² **都是 30.4 s**，看着像「完全没差」，
> 和上表矛盾。原因是那两次都是在**该形状的首次请求**上测的 —— 2048² 首跑要付
> 形状特化/显存分配的一次性开销（约 +5 s）—— 冷启动量级正好把 10% 的差异盖住了。
> **测这类对比必须先对该形状预热，再取多次中位数。** 上表就是这么测的。

### 8.3 两副本 = 2.00× 吞吐

`max_num_seqs: 1`，所以一个副本一次只服务一个请求。4 卡拆成两个完整副本
（各 2 卡，stage0 一张 + stage1 一张），实测：

| 方式 | 2 张 2048² 总计 | 单张均摊 |
| --- | --- | --- |
| 单副本串行 | 51.3 s | 25.6 s |
| 两副本并行 | 25.8 s | 12.9 s |

#### 吞吐 1.99×，单请求延迟完全不变（25.6 s 对 25.8 s）。

注意两副本常驻时 stage-1 峰值到 **39.3 / 40 GiB**，2048² 下已经贴着上限，
再开并发或加长提示词就要换 80 G 卡。

> 踩坑：`docker run --gpus "device=2,3"` 会把宿主 2/3 重映射成容器内的 0/1。
> 部署 yaml 里的 `devices:` 是**容器内**编号，副本 B 必须照样写 `"0"`/`"1"`，
> 写成 `"2"`/`"3"` 会以 `NVMLError_InvalidArgument` 起不来。

## 9. 层分解（Ming-Image-0.1-Design-Layer）

0.1-Design-Layer 就是能拆图层那个仓，已一并下载并跑通。

- 权重：`/nfs-models/wuhanjisuan894/models/Ming-Image-0.1-Design-Layer`，
  39 文件 / **65.19 GB**（比 0.2-Design 大 12 GB，DiT 从 5 分片变 9 分片），
  逐文件 sha256 全绿。同一个下载脚本靠 `REPO` / `SUBDIR` / `SLUG` 复用。
- 管线判别：它的 `transformer/config.json` 是
  `alignment_padding_mode: learned` + `multi_frame_output: true`，
  `mlp/config.json` 又带 Design 那套直连 VLM 契约 —— 正好命中补丁里
  `_resolve_ming_pipeline_class()` 的分层分支，自动派到
  `MingImageLayeredDiffusionPipeline`，**不需要为它单独改代码**。
- 请求要带参考图 + `num_layers`（`extra_body`）+ `guidance_scale: 2.0`。

实测（1024²、12 步、seed 42，输入用一张 2048² 海报）：

| num_layers | 返回张数 | 耗时 |
| --- | --- | --- |
| 3 | 4（1 合成 + 3 层） | 43.8 s |
| 2 | 3（1 合成 + 2 层） | 32.0 s |

首批产物在 `附件/ming-image-02/layer/`：

- `minglayer_0.png` —— 合成图，**高度还原输入**（连输入里重复的 "Volume One"
  都照抄），说明参考图条件通路是通的。
- `minglayer_3.png` —— 文字层，**98.2% 像素 alpha=0**，是真透明图层，
  证明引擎没丢 alpha 通道。
- `minglayer_2.png` / `minglayer2_2.png` —— 枝叶层，物件被干净地从背景里抠出来了，
  但输出是**不透明**的浅灰底。

### 9.1 透明物件层：根因是**层序写反了**（已解决）

第一版我按「背景 → 前景」写提示词，枝叶层输出 0% 透明。查了官方样例
`assets/layer_samples/card_making_prompt.txt` 才发现两件事：

1. **层序必须前景 → 背景**。官方六层例子是 Layer 1 = 文字、Layer 2/3 = 插画、
   Layer 4 = 缎带、Layer 5 = 卡面、**Layer 6 = 纯色背景**。
2. **完全不用提「透明 / alpha」**。透明是模型按层角色自己推的，写了反而干扰。
3. 头部格式要照抄：`Decompose this image into N layers with the following specifications:`
   然后空行，再 `Number of layers: N`，再逐行 `Layer K: ...`。

按官方格式重写后（同一张输入、同 seed、同 12 步）：

| 输出 | 旧提示词（背景在前） | 官方格式（前景在前） |
| --- | --- | --- |
| 合成图 | 不透明 | 不透明 |
| Layer 1 文字 | — | **98.2% 透明** |
| Layer 2 枝叶 | 0% 透明（灰底） | **94.3% 透明** |
| Layer 3 背景 | 不透明 | 不透明 |

产物：`附件/ming-image-02/layer/v3_0..3.png`。

### 9.2 客观校验：三层能叠回合成图

把 Layer 3（背景）→ Layer 2（枝叶）→ Layer 1（文字）按 alpha 自底向上合成，
与模型自己返回的合成图比：

```text
平均绝对误差 1.21/255（95 分位 5.0）
alpha 通道误差 0.00/255
```text

也就是这组图层是**真正互相自洽的一次分解**，不是各画各的。这条可以当回归指标用：
叠加重构误差一旦上到几十，就说明层序或层数写错了。

结论：**透明物件层可用，瓶颈在提示词写法，不在引擎。**

## 10. 接 `ling-ui-design` skill（设计稿 → 可交互界面）的可行性实测

### 10.1 这个 skill 到底调什么

`inclusionAI/ling-cookbook` 里的 `ling-ui-design` 是个 agent skill，链路是
「出参考图 → 拆层 → 抠素材 → LLM 写 HTML/CSS → 浏览器截图自检」。它只碰两个图像接口
（默认打 Novita：`https://api.novita.ai/openai/v1/`）：

| 脚本 | 路由 | 请求体 |
| --- | --- | --- |
| `generate_image.py` | `POST /images/generations` | JSON `{model, prompt, output_format, response_format, enable_thinking}` |
| `decompose_layers.py` | `POST /images/edits` | multipart `{model, prompt, size, images[]（字段名 "image"）, output_format, response_format, use_pe, get_assets, num_inference_steps, seed, num_layers, stream}` |

默认模型 ID 是 **0.1** 版（`ming-image-0.1-design` / `ming-image-0.1-design-layer`），
不是 0.2；可用 `LING_UI_DESIGN_IMAGE_MODEL` / `..._DECOMPOSE_MODEL` 覆盖。
响应侧它只要求 `body["data"]` 是列表、每项带 `b64_json`（优先）或 `url`。

写代码那段 LLM 不在 skill 里 —— skill 是给任意 coding agent 用的，硬要求只有
「模型能看图 + 能写前端」；Ling-3.2-flash 是官方搭配（同厂、原生多模态、1M 上下文）。

### 10.2 我们的端点差在哪（逐字段实测）

| 差异 | 我们的实况 | 后果 |
| --- | --- | --- |
| `/v1/images/edits` 的图片槽位 | 硬编码 `multi_modal_data["image"]`，绕过 `image_to_image_prompt_builder` | **500**：`multi_modal_data['img2img'] is empty ...`。Ming-Image 的 i2i 要的是 `img2img` |
| `reference_image` 字段 | 不被当作主图 | **422**：`Field 'image' or 'url' is required` |
| 层数参数名 | 我们叫 `layers` | skill 传 `num_layers`，不生效 |
| `response_format` | 只支持 `b64_json` | skill 传 `url` 直接 **400** |
| `use_pe` / `get_assets` / `enable_thinking` | 没有这些能力 | 被忽略 |
| `size` 语义 | 我们是 `WxH` | skill 传 `auto`/`512`/`1k`/`2k` |
| 返回张数 | **合成图 + N 层 = N+1 张** | skill 用 `validate_layers(len == num_layers)` 校验，多一张就把合成图当 Layer 1，**角色整体错位** |

唯一从头到尾可用的入口是 `/v1/chat/completions`（`modalities: ["image"]` +
`extra_body.num_layers`）—— 我们前面所有拆层实验走的都是它。

### 10.3 适配层

写了 `deploy-configs/ming-image-02-a100/ling_ui_adapter.py`：对外暴露
`/v1/images/generations` 与 `/v1/images/edits`（就是 skill 要的那两条），内部翻译成
`/v1/chat/completions`。它做四件事：

1. 模型 ID 映射：`ming-image-0.1-design*` → 我们实际服务的模型路径；
2. 字段翻译：`num_layers`→`extra_body.num_layers`、`size` 字符串→`height/width`、
   `guidance_scale` 按变体给默认（Design 1.0 / Layer 2.0）；
3. **丢掉第 0 张合成图**，让返回张数等于 `num_layers`，角色才对得上；
4. `size="auto"` 时长边压到 `AUTO_SIZE_CAP`（默认 1024）—— 2K 输入 + 4 层在 40 GB 上直接 OOM。

skill 侧只需改一个变量：

```bash
export LING_UI_DESIGN_API_BASE=http://<gpu5>:8090/v1
export LING_UI_DESIGN_API_KEY=local-noauth     # skill 强制要求非空，这层不校验
```bash

### 10.4 实测

跨节点（skill 跑在 devm，模型在 gpu5）：

| 步骤 | 结果 |
| --- | --- |
| `/images/generations`（0.2-Design，出 UI 稿） | HTTP 200，7.1 s，1024² 464 KB |
| `/images/edits`（0.1-Layer，4 层） | HTTP 200，45.4 s，返回 **4 张**（合成图已被适配层去掉） |
| 同上前提下 3 层 | HTTP 200，50.9 s，返回 5 张（未去合成图时的旧行为） |

### 10.5 关键发现：`use_pe` 是承重的，不是可选项

skill 生产用的默认提示词是「角色式」四层（text / image / container / background），
最后一行只写 `Layer 4 (background): Remaining empty page canvas only.` —— 它指望
**服务端 `use_pe: true` 把提示词改写具体**。我们把 `use_pe` 忽略了，等于少了一环：

| 提示词 | background 层 | 4 层叠回原图误差 | 合成后 alpha |
| --- | --- | --- | --- |
| skill 默认（PE 被忽略） | 100% 透明（空） | **142.0 / 255** | 68 |
| 逐层写到具体元素（PE 本该产出） | **0% 透明（正常）** | **1.2 / 255** | 255 |

也就是说：**引擎的拆层本身是准的（误差 1.2/255），差的是提示词改写这一环。**
这也正好回答了上一个问题里 Ling VLM 在这个链路里的第二个作用 —— 除了写代码，
它还负责层分解前的提示词改写（官方 PE 推荐 `Ling-3.0-flash-VL` / `qwen3.8-27B`）。

要补这一环，两条路：

- 调 skill 时传 `--no-pe` 并自己给已经写细的 `--prompt-file`（现状下最省事的用法）；
- 或者在我们的部署侧接一个 PE 步骤（一个 VLM 调用），把 `use_pe` 真正实现。

### 10.6 还剩什么

- `get_assets`（素材候选抽取）没实现：skill 的 `crop_elements.py` 会拿不到候选，
  但可以退化成对 `role in ("image","background")` 的图层本地裁剪。
- Ling-3.2-flash 那段没跑：需要 API key（我没有），且 560B 参数在 A100-40G 上无法自托管。
- `/v1/images/edits` 的 `img2img` 槽位那个 bug 建议上游修：让该路由走
  `image_to_image_prompt_builder`，这样 Ming-Image / Bagel 这类声明 `img2img` 的管线
  就不用非走 chat 不可，适配层也能薄一半。

## 11. 不用 Ling API：agent 自己当 PE + 写代码，跑通「设计稿 → 可交互页面」

§10 里剩下的两条（`use_pe` 提示词改写、`get_assets` 素材抽取）其实都不必在服务端实现 ——
它们本来就是 VLM 的活。`ling-ui-design` 是个 **agent skill**，设计意图就是让跑它的 agent
去做这两件事。所以直接让 agent 顶上，整条链不需要任何 Ling API key。

这一节就是实跑记录。

### 11.1 流程

| 环节 | 谁做 | 做法 |
| --- | --- | --- |
| 出参考图 | Ming-Image-0.2-Design（自托管） | `/v1/chat/completions`，7.1 s |
| **提示词改写（= `use_pe`）** | **agent（我）** | 看图后手写四层规格，把每层写到「哪些字、什么颜色、在哪个位置」 |
| 拆层 | Ming-Image-0.1-Design-Layer（自托管） | 45.6 s，5 帧 |
| 自洽校验 | 脚本 | 四层叠回合成图 **1.05/255**，alpha 0.02/255 → 合格 |
| **素材抽取（= `get_assets`）** | **脚本 + agent** | image 层按 alpha 连通区域切成 3 个图标，78×78 |
| 量几何 | agent | container 层连通区域给出按钮/卡片精确盒，像素采样给颜色 |
| **写 HTML/CSS** | **agent（我）** | 真实文案按 brief，不照抄参考图里模型的错字 |
| 视觉验证 | agent | headless Chrome 1024² 截图，逐元素对齐，迭代 3 轮 |

### 11.2 对齐结果

参考图 vs 我写的页面（同 1024×1024）：

| 指标 | 结果 |
| --- | --- |
| 标题两行 y 位置 | 260/343 vs 参考 259/344（**±1 px**） |
| 卡片图标底框 | (85, 757) 51×51 vs 参考 (85, 757) 51×51（**完全一致**） |
| 卡顶 y | 736 vs 参考 736（**一致**） |
| 暗像素 IoU | 0.588 |
| 整图平均绝对差 | **6.06 / 255** |

剩下的差异主要来自**字型**：参考图用的是几何无衬线（Poppins 一类），本地只有系统字体栈，
所以笔画粗细和字形略有不同。布局、配色、层级、图标都对得上。

产物：`附件/ming-image-02/ui-to-page/`

- `reference.png` 模型出的设计稿
- `render.png` 我写的页面渲染
- `side_by_side.png` 并排对比
- `index.html` + `assets/icon_0..2.png`（素材是从 image 层抠出来的，不是重画的）

### 11.3 结论

- **`use_pe` / `get_assets` 可以合法地由 agent 承担**，不必在引擎侧实现。
  代价是每次要 agent 在场；换成纯 API 调用方（非 agent）时仍然需要服务端 PE。
- 用法上：调 skill 时给 `--no-pe` + 自己的 `--prompt-file`，素材抽取用
  `deploy-configs/ming-image-02-a100/ui_to_page.py`（本节的脚本化版本，已实测可复现
  同样的 1.05/255 与 3 个素材）。
- 这条链对**硬件**的要求仍然是前面那两条：stage0 需要 0.95 显存占比、stage1 要关编译；
  层分解 4 层只能跑 1024²（2K + 4 层在 40 GB 上 OOM，见 §10.3 的 `AUTO_SIZE_CAP`）。

## 12. 4096×4096（超出官方推荐档）实测

官方推荐是 2048² 默认、2K 级 bucket 最大。这里把 4096² 也压了一遍，结论是**能跑，
但必须开 VAE tiling，而且会翻出第三个引擎 bug。**

### 12.1 结果

| 分辨率 | VAE tiling | 结果 | 耗时 | stage-1 峰值 |
| --- | --- | --- | --- | --- |
| 2048² | 关 | OK | 25.3 s | 37.3 GiB |
| 2048² | **开** | OK | 29.3 s | ≤26.6 GiB |
| 4096² | 关 | **OOM** | 207.7 s 后失败 | 39.2 GiB（爆） |
| 4096² | **开** | **OK** | **220.3 s** | **26.6 GiB** |

stage-0 与分辨率无关，一直是 38.0 GiB（它只产 1 个 latent token）。

两个要点：

1. **tiling 是 4096² 的必要条件，不是优化项。** 不开的话 DiT 的 12 步能跑完，
   是**进入 VAE 解码时才 OOM**（`Tried to allocate 1.50 GiB`，已占 39.22 GiB）——
   也就是白等 3.5 分钟才失败，这个失败模式很坑，部署时务必先把 tiling 打开。
2. **tiling 的代价是延迟 +16%**（2048²：25.3 → 29.3 s），换 ~10 GiB 显存。
   所以 2048² 且显存够用时不要开；上 4096² 必须开。

### 12.2 4096² 是真细节，不是放大

1:1 裁切能看到叶片气孔纹理、枝条纤维、纸张颗粒：

- `附件/ming-image-02/4096/4096_crop_1to1.png`（700×500 中心 1:1 裁切）
- `附件/ming-image-02/4096/4096_preview1024.png`（整图 1024 预览）

完整产物 `gen_4096x4096.png` 19.88 MB / 4096×4096 RGBA，落在
`/nfs-models/wuhanjisuan894/ming02/gen_4096x4096.png`。

值得注意的是：4096² 下模型**重新构图**了（画面里多了第二、第三枝桉叶，标题缩到左上角），
不是把 2048² 的结果拉伸。所以同一 prompt 换分辨率会得到不同构图，做对比实验时要固定尺寸。

### 12.3 顺带翻出第三个引擎 bug：原生 `/v1/images/generations` 也不可用

第一次试 4096² 时走的是原生 `/v1/images/generations`，结果：

```text
ValueError: Ming-Image prompt is shorter than its image-query suffix.
  model_executor/stage_input_processors/ming_image.py:31 _validate_query_suffix
```text

该路由没有给 stage-0 的 prompt 拼上 256 个 image-query token，桥接层直接拒绝。
更糟的是这个异常在 orchestrator 里被当成 fatal，**把整个实例关掉了**
（`[Orchestrator] Shutting down all 2 client(s)`，容器退出）——一个畸形请求不该打死服务。

所以现状汇总：**Ming-Image 在这个部署里只有 `/v1/chat/completions` 一条路可用**，
原生 `/v1/images/generations`（缺 query token）和 `/v1/images/edits`（图片塞错模态键）
都不可用。这也解释了为什么 §10 的适配层不是「图省事」而是必需。

## 13. 优化空间：把仓库里现成的手段逐个试了一遍

结论先说：**最大的一块是「减步数」，第二块是调对 TeaCache 阈值，两者可以叠加，2048² 从
28.9 s 降到 16.7 s（−42%）。** 序列并行这条路走不通（模型不支持），torch.compile
被镜像的 vLLM 版本堵住（潜在最大、但当前拿不到）。

### 13.1 延迟：全部实测数字

2048×2048、12→8 步、seed 42、同提示词，每档两次预热 + 两次取最小值：

| 配置 | 2048² 延迟 | 相对基线 | 画质（SSIM / PSNR，对 12 步基线） |
| --- | --- | --- | --- |
| 12 步，无缓存（基线） | 28.9 s | — | 1.000 / ∞ |
| **8 步，无缓存** | **21.7 s** | **−25%** | **0.9701 / 24.9 dB** |
| 12 步 + TeaCache 0.4 | 24.2 s | −16% | 0.9526 / 22.3 dB |
| 12 步 + TeaCache 0.6 | 19.1 s | −34% | 0.9148 / 19.1 dB |
| **8 步 + TeaCache 0.4** | **16.7 s** | **−42%** | 约 0.94（两档叠加，略低于单独 8 步） |

1024² 上同方向的结论：5.8 s 基线 → 8 步 4.5 s → +TC0.6 4.1 s。

推荐档：

| 目标 | 配置 | 2048² |
| --- | --- | --- |
| 保真优先 | 8 步，不开缓存 | 21.7 s |
| **均衡（推荐）** | 8 步 + TeaCache 0.4 | 16.7 s |
| 极致速度 | 8 步 + TeaCache 0.6 | ~14 s（画质待评） |

对应配置：`deploy-configs/ming-image-02-a100/ming_image_a100_fast.yaml`
（`default_sampling_params.num_inference_steps: 8` + `cache_backend: tea_cache`,
`rel_l1_thresh: 0.4`）。

### 13.2 TeaCache 的关键坑：默认阈值对这个模型完全无效

`cache_backend: tea_cache` 用默认 `rel_l1_thresh=0.2`（Z-Image 标定值）时，
日志明确显示已挂载——

```text
Using custom TeaCache enabler for model: MingImageDiffusionPipeline
TeaCache applied to Ming-Image variant=Design with rel_l1_thresh=0.2
```text

——但**一处跳步都没有**：1024² 5.8→5.8 s、2048² 29.0→29.6 s。原因是
Ming-Image-0.2 是 **12 步 DMD 蒸馏**模型，步长跨度大，相邻步的 modulated input L1
距离全程超过 0.2，缓存永远不触发。把阈值提到 0.4 才开始有收益，0.6 收益最大。

也就是说：**TeaCache 在这种少步蒸馏模型上必须重设阈值**，照搬 50 步模型的默认值等于没开。
（文档也提过「few-step distilled models gain less」，实测确认到「默认阈值等于零收益」。）

### 13.3 资源占用

| 资源 | 现状 | 可动的杠杆 |
| --- | --- | --- |
| stage-0（mllm） | 38.0 / 40 GiB，**与分辨率无关** | 只被 34 GB 权重支配 → 只能 TP / 量化 / offload；`max_num_seqs` 只能 1 |
| stage-1（DiT）@2048² | 37.3 GiB 不开 tiling；**≤26.6 GiB 开 tiling** | `vae_use_tiling` 是省显存主力，代价 +16% 延迟（25.3→29.3 s @2048²） |
| stage-1 @2048² TP2 | 32.7 GiB/卡 | 省 ~3.8 GiB，但延迟只 −11%（PCIE 无 NVLink） |
| stage-1 @4096² | 26.6 GiB 开 tiling（不开必 OOM） | tiling 是硬前提 |

### 13.4 试过但走不通的两条路

1. **序列并行（Ulysses / ring）——模型不支持。**
   `grep ulysses|sequence_parallel` 在 `diffusion/models/ming_image/` 和
   `diffusion/models/z_image/` 下**零命中**，这两个 DiT 没接 SP。
   composable_parallel 里 `sp_ulysses` / `sp_ring` 目前也仍是 reserved（声明即抛
   `AxisTranslationError`）。所以多卡只剩 TP，而 TP 在 1024² 反而更慢（见 §8.2）。
2. **`torch.compile`（regional）——被 vLLM 版本堵住。**
   这本该是最大的一块（能吃到 Inductor 融合），但镜像里 vLLM 0.33.0 的 flash-attn
   varlen 是 ctypes `_FuncPtr`，`fullgraph=True` 下 dynamo 直接硬失败（§3.2）。
   换到版本匹配的构建后应当首先重试这一项。

### 13.5 还可以继续挖的

- **DiT FP8 量化**：stage-1 权重才 12.3 GB，FP8 能再省 ~6 GB 并可能提速；
  仓库有量化调研文档（`docs/vLLM-Omni-大模型量化与Offload可行性调研.md`），本次未做。
- **stage-0 量化 / offload**：38/40 GiB 是当前并发上限的唯一约束，量化到 INT8/FP8
  才能谈多并发，收益是吞吐而不是单请求延迟。
- **重标定 TeaCache 系数**：现有 `ZImageTransformer2DModel` 系数是给标准 Z-Image 的，
  用 Ming-Image 自己的数据重新拟合后，同阈值下的跳步判定会更准（画质更好或更快）。

## 14. 三个 bug 的修复与真机验证

全部改成「本仓 `vllm_omni/` 落上游形状的修改 + 调试期以只读 bind mount 外挂到镜像」，
外挂补丁共 5 个文件，`run_ming02.sh` 会自动挂实际存在的那些。

### 14.1 修复清单

| # | 文件 | 问题 | 修法 |
| --- | --- | --- | --- |
| 1 | `diffusion/data.py` | Design 被按 `model_type` 无条件派给 flash-omni 管线 | 显式选择优先 + 用 `mlp/config.json` 判别 Design/Layered/flash-omni |
| 2 | `diffusion/models/ming_image/pipeline.py` | `setup_compile()` 忽略 `granularity: none` | `none`/`full`/`regional` 三种语义对齐通用 runner |
| 3a | `entrypoints/openai/serving_chat.py` | `_build_multistage_generation_inputs` 丢了 `mm_processor_kwargs["modalities"]` 和 `multi_modal_uuids` | 与 chat 图像分支对齐，两处都补上 |
| 3b | `engine/orchestrator.py` | 桥接抛出的非白名单异常穿透 dispatch 守卫 → 整个实例下线 | 增加 catch-all：只失败该请求（500），保留 traceback |
| 3c | `model_executor/stage_input_processors/ming_image.py` | 请求形态错误抛裸 `ValueError` | 改抛 `OmniClientError`（→ 400），语义正确 |
| 3d | `entrypoints/openai/api_server.py` | `/v1/images/edits` 多阶段分支 `result` 未绑定，单阶段分支 `cot_output` 未绑定 | 分支前统一初始化 |

其中 3a 一条改动同时修好了两个症状：`/v1/images/generations` 缺 query token、
`/v1/images/edits` 的 `img2img` 挂不上数据。3d 说明 `/v1/images/edits` 对**所有**多阶段
管线都是坏的（不只是 Ming-Image），因为它是在出完图、构造响应时才 `UnboundLocalError`。

### 14.2 验证结果（外挂 5 个补丁的真实实例）

| 用例 | 修复前 | 修复后 |
| --- | --- | --- |
| `POST /v1/images/generations`（t2i 1024²） | 500，**且整个实例退出** | **200，7.5 s，4.2 MB PNG** |
| `POST /v1/images/edits`（参考图 + 2 层） | 500 `multi_modal_data['img2img'] is empty` | **200，24.4 s，返回 3 张**（合成图 + 2 层） |
| `negative_prompt`（模型明确拒绝） | 400（但同类未知异常会杀服务） | **400，且之后 `/health` 仍 200** |
| Design t2i 带 `layers` 默认值 | — | 回退掉错误的 `layers` 回退后正常（该字段默认 4，会误触「Design 只能出 1 帧」） |

> 一个反例值得记：我一度让桥接在缺 `num_layers` 时回退读 `sampling_params.layers`，
> 想顺手支持 edits 路由的 `layers` 字段。但该字段**默认值就是 4**，结果所有 t2i 请求
> 都被当成 4 层，报 `Ming-Image Design supports exactly one output frame`。已回退，
> 并在代码注释里写清为什么不能这么做。分层请求请走 `extra_body.num_layers`
> （chat 路由或 `ling_ui_adapter.py`）。

回归测试：`tests/model_executor/models/ming_image/test_config_and_pipeline.py` 新增 6 个
用例覆盖管线判别（Design / Layered / flash-omni / 不可识别 + 两个端到端），容器内 6 passed。

## 15. 多卡线性度：明确**不线性**，以及全部叠加后的最优档

### 15.1 扩展性实测（2048²，12 步，同 seed，带 VAE tiling）

| GPU 数 | 拓扑 | 1024² | 2048² | 相对 2 卡 |
| --- | --- | --- | --- | --- |
| 2 | stage0 TP1 + stage1 TP1 | **5.8 s** | **28.9 s** | — |
| 3 | stage0 TP1 + stage1 TP2 | 6.2 s | 26.5 s | −8.3% |
| 4 | stage0 TP2 + stage1 TP2 | 5.3 s | 23.8 s | −17.6% |

**2 卡 → 4 卡只有 1.22× 加速（理想应是 2×），并行效率约 22%。** 不是线性，也远不是
「两卡耗时减半」。原因三个：

1. **只有 DiT 真正吃并行。** stage0 是单 token 的 AR 解码，加 TP 只多两次 all-reduce；
   stage0+VAE 是固定开销，按 Amdahl 定律压住整体。
2. **A100-PCIE 无 NVLink**，TP 的 all-reduce 走 PCIe；connector（6.17 GB）不随 TP 切分，
   每张卡复制一份。
3. **3 卡那档第 3 张卡只加速 DiT**，1024² 反而更慢（5.8→6.2 s），说明小分辨率下
   通信开销盖过算力收益。

> 4 卡全用那档（stage0 也 TP2）在 1024² 是唯一比 2 卡快的多卡配置（5.3 vs 5.8 s），
> 因为小分辨率下固定开销占比大，加速 stage0 才有意义。
>
> 顺带一个有用的副作用：stage0 开 TP2 后权重切半（~19 GB/卡），vLLM 把省下的显存
> 全转成 KV cache（`gpu_memory_utilization: 0.95` 会顶满），所以**这是提高并发的钥匙**，
> 只是当前 `max_num_seqs: 1` 把它浪费了。

### 15.2 真正「线性」的是吞吐，不是延迟

| 用法 | 结果 |
| --- | --- |
| 2 卡 × 1 副本 | 基线，延迟见上 |
| 2 卡 × 2 副本 | **吞吐 1.99×，单请求延迟完全不变**（§8.3） |
| 4 卡 × 1 流水线（各种 TP 组合） | 延迟 −8% ~ −18%，不划算 |

想要 4 卡「翻倍」，答案是**两副本**，不是加 TP。

### 15.3 全部叠加后的最优档

4 卡 + 8 步 + TeaCache 0.4（`vae_use_tiling` 打开）：

| 分辨率 | 基线（2 卡/12 步/无缓存） | 最优档 | 提升 |
| --- | --- | --- | --- |
| 1024² | 5.8 s | **3.5 s** | **−40%** |
| 2048² | 28.9 s | **14.2 s** | **−51%（2.03×）** |

TeaCache 确实挂上了（`TeaCache applied ... rel_l1_thresh=0.4`）。各项增益近似可乘：
4 卡 −17.6% × 8 步 −25% × TeaCache −16% ≈ −46%，实测 −51%（略优于线性叠加）。

### 15.4 通读 `docs/` 后：还有哪些手段、能不能用

| 文档 | 对本模型 | 说明 |
| --- | --- | --- |
| `feature/teacache.md` | ✅ 已用，**必须改阈值** | 默认 0.2 对蒸馏模型零收益，实测见 §13.2 |
| `feature/tensor_parallel.md` | ✅ 已测 | DiT 仅支持 tp∈{1,2}；SCale 不线性，见 §8、§15.1 |
| `feature/vae_parallel.md` | ⚠️ 未测，有潜力 | `vae_patch_parallel_size`；2048²/4096² 的 VAE 解码是大头（tiling 省 10 GiB 就是证据），多卡切 VAE patch 应能吃到收益。需要 >=2 卡给 diffusion stage，可与 TP 叠加 |
| `feature/cfg_parallel.md` | ⚠️ **对层分解适用** | CFG-Parallel 只在 CFG>1 时有用。t2i 用 `guidance_scale=1.0` 没有 CFG 分支，用不上；但**层分解用 `guidance_scale=2.0`，有两条分支**，理论上可以把两条分支分到两张卡上，接近 2× —— 这是本次唯一没试但明显有收益空间的一项 |
| `feature/cache_dit.md` | ❌ 不可用 | 需要模型声明 `_cache_dit_adapter_config` 或内置适配器；`z_image/`、`ming_image/` 都**没有声明**，开了会抛 `no model-declared _cache_dit_adapter_config`。要用得自己写适配器 |
| `feature/sequence_parallel.md` | ✅ **可用，且比 TP 更快** | 之前判定「不可用」是错的：SP 实现在**共享 attention 层**（`attention/layer.py` + `attention/parallel/ulysses_allgather.py`），不走模型代码，所以任何用该层的 DiT 都能开。实测见 §16。`window_sequence_parallel` 仍是 SeedVR2 专用 |
| `feature/diffusion_continuous_batching.md` | ⚠️ 受阻 | 连续批处理能提吞吐，但 stage0 `max_num_seqs` 只能 1（38/40 GiB 权重占满），要先做 stage0 量化/offload |
| `feature/quantization.md` + `user_guide/quantization/` | ⚠️ 未做 | DiT FP8 能省 ~6 GB，也可能提速；这是下一步最值得做的 |
| `feature/offloader/`、`host_weight_runtime.md` | ⚠️ 未做 | 给 stage0 省显存、换并发，属吞吐向 |
| `feature/skip_softmax.md`、`fastvideo_vsa`、`sage_attn` | ❌ 不适用 | 面向视频稀疏注意力 / 量化注意力；图像 DiT 的 `roles=['self']` 用不上 |
| `feature/async_chunk.md`、`async_diffusion_output.md` | ❌ 不适用 | 面向流式音频/视频分块，图像是单帧一次出 |

### 15.5 修正 §3.2 / §13.4 的一处结论

我先前说「`torch.compile` 被镜像的 vLLM 版本堵死，是最大且拿不到的一块」——
**只对 `FLASH_ATTN` 后端成立**。把扩散注意力后端换成 `TORCH_SDPA`
（`DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`，或 `--diffusion-attention-backend`）之后，
Dynamo 能 trace，`regional` 编译**真的跑起来了**：

```text
Resolved diffusion attention backend 'SDPA' for role='self' via attention_config.default
Regional compilation applied to 34 module(s) for repeated blocks ['ZImageTransformerBlock'].
```text

但实测收益≈0：SDPA+编译 28.8 s vs FLASH_ATTN+不编译 28.9 s（2048²），
1024² 5.6 vs 5.8 s。也就是说 **SDPA 比 FLASH_ATTN 慢的那点，刚好被 Inductor 融合补回来**，
净收益为零。结论从「拿不到」改成「拿到了但没用」——
这个 DiT 是访存/带宽受限，不是 kernel launch 受限，所以编译帮不上忙。

## 16. 4 卡上 4096²、以及 Ulysses 序列并行

### 16.1 先更正一个错判

§15.4 里我写「两个 DiT 都没接 ulysses/ring，SP 不可用」——**这是错的**。我当时只 grep 了
`diffusion/models/ming_image/` 和 `z_image/`，而 SP 其实实现在**共享 attention 层**：

- `vllm_omni/diffusion/attention/layer.py`（ulysses / ring / allgather_kv 策略）
- `vllm_omni/diffusion/attention/parallel/ulysses_allgather.py`

所以任何用这层的 DiT 都能开 SP，不需要模型侧改代码。实测日志：

```text
Applying sequence parallelism to MingImageTransformer2DModel (transformer)
  (sp_size=2, ulysses=2, ring=1, allgather=1)
```text

配置方式（stage 级）：

```yaml
  - stage_id: 1
    tensor_parallel_size: 1
    devices: "2,3"
    parallel_config:
      ulysses_degree: 2      # sequence_parallel_size 会自动 = ulysses*ring*allgather
```bash

### 16.2 Ulysses 比 TP 更快

4 卡（stage0 TP2 + stage1 2 卡），2048²，均开 TeaCache 0.4：

| stage1 并行方式 | 12 步 | 8 步 | stage1 单卡显存 |
| --- | --- | --- | --- |
| TP2 | 24.2 s | 14.2 s | 12.7 GiB |
| **Ulysses SP2** | **19.8 s** | 14.3 s | 19.4 GiB |

12 步下 **SP 比 TP 快 18%**；8 步下打平。代价是**显存反过来**：SP 不切权重，
每张卡留全量权重（19.4 GiB），TP 才切（12.7 GiB）。所以：

- 要**快**且显存够 → SP
- 要**省显存**（2048² 贴 40 GiB 时）→ TP

**SP 输出正确性**：SP2 的 2048² 结果与 2 卡基线 SSIM 0.957（差异主要来自 TeaCache 开/
关，不是结构性问题），4096² 的 12 步结果目视清晰无接缝。

### 16.3 4 卡能上 4096²

配置 `ming_image_a100_sp2_4k.yaml`（stage0 TP2 + stage1 Ulysses SP2 + VAE tiling + TC 0.4）：

| 配置 | 4096² 12 步 | 相对 2 卡 | stage1 单卡显存 |
| --- | --- | --- | --- |
| 2 卡（无 SP、无缓存） | 220.3 s | — | 26.6 GiB |
| **4 卡 SP2 + TC0.4** | **128.3 s** | **−42%** | 28.7 GiB |

能跑、也明显更快。

### 16.4 但 **8 步在 4096² 会塌**（重要）

同一 4 卡 SP2 配置下，8 步的 4096² 出现明显劣化：画面里出现**硬边矩形**、右侧大片糊掉、
文字乱码；而 12 步同配置**干净无接缝**。

```text
4096² × 8 步  → 128.3s？不，是 94.7 s，但画质塌了
4096² × 12 步 → 128.3 s，干净
```text

结论：**减步数的收益只在 1024²/2048² 成立，4096² 必须回到 12 步。**
降步数在低分辨率安全、在高分辨率不安全，这条差异此前没料到（1024²/2048² 的 8 步
SSIM 仍有 0.97）。

### 16.5 还能再往上试的

- 4 卡 SP2 在 4096² 时 stage1 只占 28.7 GiB，**还有余量**：可以试着关掉 `vae_use_tiling`，
  省掉那 +16% 的 tiling 代价；也可以继续把 `ulysses_degree` 提到 4（stage1 独占 4 卡、
  stage0 另借卡，或 stage0 用 CPU/量化腾卡）。
- `cfg_parallel`：层分解（CFG=2.0 有双分支）仍然是最有希望的一项，未测。

## 17. 官方推荐分辨率 vs 4096：4096 **不在**官方清单里

### 17.1 官方原文（model card「Recommended settings」）

- Size：**2048 × 2048** 默认；2K 级示例 **2560×1440**（16:9）、**2432×1824**（4:3）、
  **1664×2496**（2:3）；快出图用 **1024 × 1024**。
- Steps **12**、CFG **1.0**、BF16、**单卡 80 GiB**（官方验证配置）。
- 原文还有一句关键的话：
  > Pass `--width` and `--height` together. **The code selects an internal 1024- or
  > 2048-level aspect-ratio bucket; arbitrary requested dimensions may receive a final resize.**

**所以 4096 不在官方推荐/验证范围内**（最大是 2048 级 bucket）。

### 17.2 但我们引擎没有 bucket —— 是按请求尺寸原生生成

`ming_image/pipeline.py` 和 `z_image/pipeline_z_image.py` 里 grep 不到任何
bucket / 目标尺寸重映射逻辑。实测四个官方档，**输出尺寸与请求精确一致**：

| 请求 | 实测输出 | 12 步耗时* |
| --- | --- | --- |
| 2048×2048（默认） | (2048, 2048) | 19.8 s |
| 2560×1440（16:9） | (2560, 1440) | 16.5 s |
| 2432×1824（4:3） | (2432, 1824) | 21.0 s |
| 1664×2496（2:3） | (1664, 2496) | 19.9 s |

\* 4 卡 SP2 + TeaCache 0.4 配置下测的，所以比 §15 的 2 卡基线快；
非方形档也都正常出图，没有报错或尺寸被改写。

也就是说：**官方 harness 会把任意尺寸吸附到 1024/2048 级 bucket（可能再 resize），
我们的实现不会** —— 请求多少就给多少。这既是能力（真正原生出图），也是风险
（尺寸超出训练分布时模型没见过）。

### 17.3 4096 是真原生，不是放大

用同一 seed、同 prompt、12 步、无缓存的两张图验证：

| 检验 | 结果 | 含义 |
| --- | --- | --- |
| 构图一致性：4096 缩到 2048 后 vs 2048 原生 | **SSIM 0.757** | ≈0.99 才是放大；0.76 说明**重新构图**了 |
| 细节量：同一区域高频能量（拉普拉斯均值） | 原生 4096 = 0.0383，2048 放大到 4096 = 0.0139 → **2.76×** | 原生确实多出细节，不是插值糊出来的 |

所以 4096 在我们的部署里是「超纲但真能用」的档位：分辨率是真的、细节是真的，
只是超出官方验证范围。目前已知的唯一代价是 **4096 不能用 8 步**（§16.4）——
12 步干净，8 步画面塌。

### 17.4 结论

| 问题 | 答案 |
| --- | --- |
| 官方推荐里有没有 4096 | **没有**。官方最大是 2048 级 bucket（2048²/2560×1440/2432×1824/1664×2496），另加 1024² 快速档 |
| 我们能不能跑 4096 | **能**，而且原生（非放大），4 卡 SP2 12 步 128.3 s |
| 官方有没有限制 | 官方 harness 会 bucket+resize；我们不 bucket，尺寸完全照请求 |
| 官方硬件前提 | 单卡 80 GiB。我们是在 2×40G / 4×40G 上拆着跑，这本身就偏离了官方验证配置 |

## 18. 对外 2048 的定档、官方步数、以及和 MiniMax-H3-Image 的对比

### 18.1 对外就锁 2048，最优配置

| 项 | 值 |
| --- | --- |
| 分辨率 | **2048×2048**（官方默认档，也是对外唯一建议档） |
| 步数 | **12**（官方推荐值，见 §18.2）；压测档 8 步仅内部用 |
| 配置 | 4 卡：stage0 TP2 + stage1 **Ulysses SP2** + `vae_use_tiling` + TeaCache 0.4 |
| 实测 | 6 条异构提示词（UI 稿/海报/图表/香水/建筑/3D 渲染）**平均 14.3 s**，区间 12.8–15.9 s |
| 峰值显存 | stage0 39.0 GiB/卡（吃满 KV）、stage1 19.4 GiB/卡 |

最短生成时间的构成（2048²）：`固定开销(≈3.5 s，含 stage0 + VAE 解码) + 8×(0.31~1.6 s DiT 单步)`。
8 步 + TeaCache 0.4 已经把 DiT 步进从 12×1.83 s 压到约 10.7 s。

> 注意：**8 步只在 1024²/2048² 安全**，4096² 必须 12 步（§16.4）。对外如果只做 2048，
> 8 步可以上，但建议先做业务侧验收（SSIM 0.97 是相对 12 步的客观差，主观是否可接受要人看）。

### 18.2 官方推荐步数就是 12

model card「Recommended settings」写明：**Sampling steps: 12**、CFG scale 1.0、BF16、
单卡 80 GiB。官方没有任何「更少步数」的推荐档，1024² 也只是换分辨率不换步数。

我们的 8 步是**压测出来的**（Ming-Image-0.2 是 DMD 蒸馏权重，12 步有余量），
属超纲用法，不是官方建议。

### 18.3 官方的测试用例：有示例素材，没有正式用例集

官方给的是**示例资产 + 两种任务**，不是一个 benchmark：

- `assets/layer_samples/card_making_input.png` + `card_making_prompt.txt`（6 层卡片示例，
  也就是 §9.1 里我用来反推提示词格式的那份）
- `assets/t2i_four_seasons_cabin_prompt.json`（Figma 式结构化提示词示例）
- `infer.py --task text-to-image | layer-decompose`，官方推荐配 PE 模型
  （`Ling-3.0-flash-VL` / `qwen3.8-27B`）

**我们仓库里倒是现成有一套 32 例的 H3-Image 用例集**：`bench/h3i-lora-kook/cases.py`，
按 人物/风格/文字/产品/场景/其他 六类分组，每条带固定 seed 与人工检查项。
§18.4 的对比就复用了其中 6 条，保证两个模型吃的是**逐字相同**的提示词。

### 18.4 和 MiniMax-H3-Image 的对比（同 6 条提示词，都用 2048×2048）

| 用例 | 类别 | Ming-Image 耗时 | H3-Image(MaaS) 耗时 |
| --- | --- | --- | --- |
| t03 UI 设置页 | text | 13.8 s | 6.6 s |
| t01 海报标题 NORTH WIND | text | 12.8 s | 10.4 s |
| o05 信息图表 Quarterly | other | 12.8 s | 9.7 s |
| c02 香水电商主图 | product | 15.2 s | 10.8 s |
| e01 清水混凝土建筑 | scene | 15.9 s | 10.7 s |
| s05 3D 台灯渲染 | style | 15.3 s | 11.2 s |
| **平均** | | **14.3 s** | **9.9 s** |

> 耗时不可直接比：Ming 是我们自托管 4×A100-40G / 8 步；H3 是 MaaS 托管（含网络+排队）。
> 右边的意义只是「同提示词下对手的大致量级」。

画质（逐条并排图见 `附件/ming-image-02/vs-h3image/`）：

| 用例 | Ming-Image 表现 | H3-Image 表现 |
| --- | --- | --- |
| **UI 设置页** | **带状态栏、模态浮层、毛玻璃背景的完整手机 UI 稿**，并排列表 + 蓝色开关 + 分隔线；文字有错（"Settintings"/"1iatxons"） | 干净的「Settings」标题 + 三行开关，标题拼写正确；但**没有状态栏/手机语境**，看起来像白卡；行标签同样是乱码 |
| 海报标题 | "NORTH WIND" 正确，字重更重、红规线更粗，整体偏「印刷海报」 | "NORTH WIND" 正确，字形更干净、字距更准，更接近现代极简海报 |
| 信息图表 | "Quarterlly"（拼错双 L），12/34/56 正确；柱体带柔和渐变，**无坐标轴、无类目标签**，偏「海报化图表」 | **"Quarterly" 拼对**；做出了**Y 轴刻度 + 类目标签**（刻度间距不均），柱色区分、边缘锐利，更「像图表」 |
| 香水电商 | **自动补了品牌字标 "CAREVANCH" + 副标题**，构图居中、有高光扫过瓶身、石材带水珠，像**广告版式成品** | 材质与光照更物理（岩石纹理、玻璃折射、自然衰减），但**不加任何排版/品牌**，标签文字乱码，更像**产品摄影** |
| 建筑 | 混凝土体块更有设计感、tilt-shift，表面偏干净，像**建筑效果图** | 真实混凝土污渍、底部青苔/草坪、室内暖光透出，**明显更像实拍照片** |

### 18.5 Ming-Image 的优势到底在哪

四条用例稳定指向同一个分工：

**Ming-Image = 美术指导 / 版式设计**：会主动补品牌字标、组织版面层级、给出「成品稿」
的样子（海报、UI 稿、电商主图、图表排版）；把文字当版式元素去排，字形偏重、有印刷感。
**代价**：物理真实感弱（混凝土太干净、玻璃高光偏绘画），长尾文字仍会拼错。

**H3-Image = 摄影 / 渲染**：材质、纹理、光照、自然场景的真实度明显更高，
坐标系/坐标轴这类结构化元素也更容易搭对；**但它不替你设计版式**——不给品牌字标、
不组织版面，文字同样是弱项（乱码标签）。

所以选型建议：

| 需求 | 选谁 |
| --- | --- |
| 设计稿 / UI 稿 / 海报 / 电商版式 / 需要「像成品广告」 | **Ming-Image** |
| 产品摄影、建筑/风景实拍感、材质渲染、需要物理真实 | **H3-Image** |
| 文字必须逐字准确 | **都不行** —— 两者都会错字，必须走「出图 → 人/agent 校对 → 局部重绘 或 后期叠字」 |

第 5 章那张 BOTANICAL 海报已经证明：**Ming-Image 在提示词写清每个字之后文字是准的**
（"BOTANICAL STUDIES" 清晰无误），所以文字能力取决于提示词结构化程度，不是模型硬缺陷。

## 19. 32 例全量对比（复用仓库 H3-Image 用例集）

用例：`bench/h3i-lora-kook/cases.py` 全部 **32 条**（portrait 6 / style 6 / text 7 / product 4 /
scene 4 / other 5），固定 seed 42，两个模型吃**逐字相同**的提示词，都跑 **2048×2048**。
Ming-Image 是我们的 4 卡 SP2 + TC0.4 + 8 步自托管；H3-Image 走 MaaS（`maas.ovaijisuan.com`,
`minimax-h3-image`）。并排图见 `附件/ming-image-02/vs-h3image/sheet_<类别>.png`（上排 Ming / 下排 H3）。

### 19.1 耗时

| 类别 | 例数 | Ming-Image | H3-Image |
| --- | --- | --- | --- |
| portrait | 6 | 15.6 s | 11.4 s |
| style | 6 | 15.5 s | 11.1 s |
| text | 7 | 14.9 s | 11.0 s |
| product | 4 | 15.3 s | 10.8 s |
| scene | 4 | 15.5 s | 11.1 s |
| other | 5 | 15.1 s | 10.1 s |
| **合计** | **32** | **15.3 s**（12.6–16.2） | **11.0 s**（6.7–12.0） |

仍不可直接比：Ming 自托管 4×A100-40G / 8 步；H3 托管（含网络+排队）。

### 19.2 逐类结论（人工看图）

| 类别 | 谁更好 | 依据 |
| --- | --- | --- |
| **portrait**（6） | **Ming 略优** | Ming 的人像更自然、身份保持更好：p01 西方面孔没有被拉成东亚审美、雀斑保留；p05 老人皱纹/毛孔真实但不过火；p06 拿杯子的手结构正确。H3 的 p05 过度锐化到近乎失真，p06 的手有轻微畸形 |
| **style**（6） | **看目标**：风格化 Ming 赢，照片风 H3 赢 | Ming 的 s01 是真·水彩媒介（整幅画在纸上），H3 更像「照片+水彩描边」；s05 3D 渲染 Ming 更符合「product visualisation」，s06 扁平插画 Ming 元素更密更设计感。H3 的 s02/s04 更接近实拍 |
| **text**（7） | **基本平手，H3 略占** | 双方 t01 海报、t04 街牌、t05 封面、t07 中文招牌**都完全正确**。差异点：**t06 数学公式 H3 写对 `E=mc²`，Ming 把上标写成 `E = mc^`**；t03 UI H3 的 "Settings" 拼对、Ming 拼成 "Settintings"，但 Ming 给出了完整手机界面（状态栏+模态+毛玻璃），H3 只有白卡。字面精度 H3 略高，界面语境 Ming 更强 |
| **product**（4） | **Ming 更像成品广告，H3 更像产品摄影** | Ming 会自己补品牌字标（c02 "CAREVANC H"）并做居中版式；H3 不加排版但材质更实（c04 汉堡的面包芝麻、肉饼juicy 程度、c03 鞋面网布纹理都更真） |
| **scene**（4） | **H3 明显更好** | e01 建筑：Ming 是干净效果图，H3 有真实混凝土污渍/栏杆/室内透光；e02 和室、e03 夜街、e04 山湖 H3 都更接近实拍，Ming 偏「壁纸感」 |
| **other**（5） | **H3 占优** | o02 奔跑动态（H3 步态舒展，Ming 偏静态）、o04 麻布微距（H3 织纹更细密）、o05 图表（**H3 有 Y 轴刻度+类目标签**，Ming 只有渐变柱无坐标轴）。o01 猫两者相当 |

### 19.3 对我前一轮判断的两处更正

1. **「人像是 H3 强项」——错了。** 实测 Ming 的 6 例人像整体更自然（身份/皮肤/手部结构），
   H3 反而有一例过度锐化、一例手部瑕疵。
2. **「Ming 文字更强」——说过了。** 32 例里双方文字命中率接近；算术/上标这类符号级
   细节 H3 更准（`mc²` vs `mc^`），而 Ming 的优势在**界面语境与版式**，不在字面精度。

### 19.4 最终定位

| 维度 | Ming-Image-0.2-Design | MiniMax-H3-Image |
| --- | --- | --- |
| 版式 / 海报 / UI 稿 / 电商成品 | ✅ **强项**：会补品牌字标、组织层级、给「成品稿」 | 弱：不替你排版 |
| 风格化媒介（水彩/扁平插画/3D 渲染） | ✅ 更贴近那个媒介 | 弱：容易退化成照片+滤镜 |
| 人像 | 略优（自然度、身份保持） | 好，但个别过度处理 |
| 物理真实（建筑/室内/街景/产品材质/微距） | 弱：偏干净、偏效果图 | ✅ **强项**：材质光照更实 |
| 结构化图表 / 数学符号 | 弱：无坐标轴、上标出错 | ✅ 更强 |
| 文字逐字准确 | 中（写清每个字时可靠） | 中 |
| 4K | 原生 4096 可用（12 步） | 平台另有 16mp 档 |

**一句话**：要「设计稿/成品版面」用 Ming-Image，要「照片/渲染真实感」用 H3-Image；
两者都不能直接信文字，仍需人/agent 校对。这正是 §10/§11 那条
「出图 → 拆层 → 抠素材 → agent 写代码」链路存在的理由。

## 20. 提示词增强（PE）与「图片虚化」：是我漏做的一环，且虚化被量化证实

### 20.1 先认账：之前的对比没做 PE

官方 README 明确写着 PE 是 **`infer.py` 之外的预处理步骤**，并且给了**完整的 rewriter
system prompt**（`assets/t2i_rewriter_system_prompt.txt`）。我 §18/§19 的 32 例对比
全部用的**原始短提示词**，而且跑的是 **8 步 + TeaCache 0.4** 的加速档 ——
两条都偏离官方推荐（12 步、无缓存）。那轮对比对 Ming-Image 不公平。

官方原文（`#text-to-image-prompt-rewriting`）：

> An instruction-following VLM can turn a short caption into a precise,
> layout-structured JSON description: Figma-style layers ordered back to front,
> with exact coordinates, hierarchy, color specs, and every rendered string quoted
> verbatim... This rewrite is a pre-processing step **outside** `infer.py`.
> Prompt enhancement (PE) can use `Ling-3.0-flash-VL` or `qwen3.8-27B`.

顺带补三条官方文档里之前没记的要点：

1. **步数/CFG 按任务分**：text-to-image 12 步 / CFG 1.0；layer-decompose 12 步 / CFG 2.0。
2. **透明背景要用固定前缀**（整句照抄，不能组合），例如
   `RGBA, 4-channel, transparent background` / `isolated subject, alpha matte, no background` /
   `带透明通道，4通道RGBA图像`。这解释了 §9 里我为什么反复试提示词才拿到透明层。
3. **官方是有测试的**（更正 §18.3）：`tests.test_inference_profile`、`tests.test_padding`
   两个无权重契约测试，加 `test_two_step_showcase_smoke` 冒烟（固定 seed 跑
   **四季度小屋 t2i** + **六层卡片拆层** 两个规范用例）。所以不是「没有用例」，
   而是「只有 2 个规范性 smoke 用例，没有分类 benchmark」——我们那套 32 例正好补这个缺口。

### 20.2 PE 已实现（用官方 system prompt + MaaS 的 qwen3.8-flash）

MaaS 上没有 `qwen3.8-27B`，但有 **`qwen3.8-flash`**；官方也接受 instruction-following VLM。
用官方原文 system prompt 跑 4 条用例，**4/4 产出符合 schema 的 JSON**：

| 用例 | schema | 层数 | 耗时 |
| --- | --- | --- | --- |
| t03 UI 设置页 | JSON ok | 5 | 34.7 s |
| o05 信息图表 | JSON ok | 6 | 38.4 s |
| t01 海报标题 | JSON ok | 3 | 12.0 s |
| c02 香水电商 | JSON ok | 3 | 19.4 s |

样例（海报那条，节选）——注意它把标题原文、归一化坐标、hex 色值都写进去了：

```json
{"canvas_settings": {"aspect_ratio": "2:3", "image_style": "high-resolution minimalist poster, cream paper texture, sharp vector typography"},
 "layers": [
   {"description": "Full-canvas cream background with generous negative space and a subtle matte paper texture.",
    "coordinates": "cx: 0.500, cy: 0.500, w: 1.000, h: 1.000", "color_specs": ["#F7F3EA"]},
   {"description": "Headline text reads \"NORTH WIND\" in heavy black sans-serif, centred at the top with wide letter spacing...",
    "coordinates": "cx: 0.500, cy: 0.180, w: 0.760, h: 0.120", "color_specs": ["#111111"]},
   {"description": "A thin red horizontal rule sits directly below the headline...", "coordinates": "cx: 0.500, cy: 0.275, w: 0.420, h: 0.006"}]}
```text

产物：`deploy-configs/ming-image-02-a100/pe_examples.json`（4 条 PE 结果，可直接喂模型）。

### 20.3 「虚化」被量化证实：Ming 的高频细节只有 H3 的 0.46 倍

用同一个降采样管线（两边都缩到 760² 再量），**Laplacian 绝对值均值（×1e-3，越大越锐）**：

| 用例 | Ming-Image | H3-Image | Ming/H3 |
| --- | --- | --- | --- |
| e01 建筑 | 19.14 | 92.08 | **0.21** |
| c02 香水 | 40.21 | 70.13 | 0.57 |
| o05 图表 | 10.78 | 17.53 | 0.61 |
| s05 3D 渲染 | 8.03 | 13.41 | 0.60 |
| t01 海报 | 7.73 | 9.31 | 0.83 |
| t03 UI 稿 | 11.89 | 9.83 | 1.21 |
| **平均** | **16.30** | **35.38** | **0.46** |

**你的判断是对的**：Ming 的出图细节量平均不到 H3 的一半，建筑那例只有 1/5。
唯一 Ming 更锐的是 UI 稿（1.21×）——这也符合它的定位（UI 是硬边缘图形）。

### 20.4 但「是不是我配置造成的」——初步证据指向「不是」

我手边有一张**官方配置**（12 步、无缓存、native 2048²）的参考图，锐度 **15.35**；
而我 8 步 + TeaCache 0.4 那批 32 例的平均是 **16.30**。

**两者几乎一样** —— 也就是说减步数和 TeaCache **没有把画面明显变糊**，
Ming 的「柔」更像是模型本身的特性（它偏绘画/设计稿质感，不是照片质感）。

⚠️ 但这个对照不严谨：参考图是**另一条 prompt**（植物海报，内容本身平滑）。
严格结论需要**同 prompt** 三配置对照，脚本已备好：
`deploy-configs/ming-image-02-a100/pe_ab.py`
（A 原始/官方配置、B PE/官方配置、C 原始/加速档，每张都算锐度）。

### 20.5 当前阻塞

跑 A/B 需要集群，而 **集群此刻整体不可达**（跳板 `27.18.114.43` 100% 丢包，
devm 与 gpu5 的 SSH 全部超时），MaaS 平台本身从本地访问正常（200）。
所以 PE 版出图**还没跑**。等集群恢复后按下面三步补齐：

```bash
# 1) 起官方配置实例（12 步、无缓存、关 tiling）
NAME=official PORT=8091 GPUS=0,1,2,3 YAML=.../ming_image_a100_official.yaml \
  bash run_ming02.sh server
# 2) 跑 A 和 B
python3 pe_ab.py --mode raw --model <ckpt> --cases ... --pe ... --outdir .../peab
python3 pe_ab.py --mode pe  --model <ckpt> --cases ... --pe ... --outdir .../peab
# 3) 换加速档再跑 C，三份 summary 对比锐度与耗时
```bash

## 21. 集群恢复后补完的 A/B：PE 的真实作用，以及虚化归因

集群在 23:20 恢复（ICMP 仍被过滤，但 TCP/SSH 通）。用**同一批 4 条 prompt**、**同一离线
复现脚本**（`pe_ab.py`，纯 numpy 锐度指标）跑完三组，官方配置为 **12 步、无缓存、关 tiling、
4 卡 SP2**。

### 21.1 三组实测（2048²，seed 42）

| 用例 | A 原始/官方 | B PE/官方 | C 原始/加速档(8步+TC0.4) | H3-Image |
| --- | --- | --- | --- | --- |
| t03 UI 稿 | 3.2 | 3.9 | 4.4 | 6.5 |
| o05 图表 | 5.7 | 3.8 | 4.0 | 6.7 |
| t01 海报 | 5.7 | 13.6 | 3.6 | 43.9 |
| c02 香水 | 31.4 | 24.7 | 29.5 | 27.8 |
| **平均锐度** | **11.5** | **11.5** | **10.4** | **21.2** |
| **平均耗时** | 20.0 s | 19.9 s | **13.8 s** | — |

（锐度 = 4 邻域 Laplacian 绝对值均值 ×1e-3；数值越大高频越多）

### 21.2 结论一：虚化**主要不是我的配置造成的**

- 官方配置 **11.5** → 加速档 **10.4**，**只降 10%**，耗时却省 30%（20.0→13.8 s）。
- 所以「8 步 + TeaCache」不是虚化的主因；Ming 的「柔」是**模型自身的图像风格**
  （它把画面渲染成印刷/设计稿质感，不是照片质感）。
- 与 H3 的差距在官方配置下依然存在：**11.5 vs 21.2（Ming 只有 54%）**。

⚠️ **指标口径要说清**：Laplacian 能量**分不清「真实细节」和「胶片颗粒/纸纹」**。
H3 的海报拿到 43.9 很大程度是因为它给米白背景也铺了颗粒；Ming 是干净平涂，所以低。
所以这个数只能说明「Ming 画面更平滑」，不能直接说「Ming 更糊」。
逐类看更准：建筑那种需要材质细节的，Ming 确实明显不足（早期对比 0.21×）；
而 UI 稿这种硬边图形 Ming 反而更锐。

### 21.3 结论二：PE 的价值不在「变锐」，在「照规格实现」

PE 前后平均锐度一样（11.5 = 11.5），但**内容正确性差别很大**：

| 用例 | A 原始 prompt | B PE 之后 |
| --- | --- | --- |
| **o05 信息图表** | 柱高与数据不符（34 最高，12 和 56 几乎一样高），双线边框 | **柱高按 12/34/56 正确比例**，三色区分，细网格线、干净白底 |
| **t01 海报** | 标题贴左上、字重很重、规矩线很长 | 按 JSON 坐标实现（cx 0.5 / cy 0.18 / w 0.76）：**居中、比例克制、留白更足**，更贴合「极简+大留白」 |
| c02 香水 | 补了品牌字标、居中版式 | 版式依 PE 的图层次序，锐度略降但构图更受控 |

并排图：`附件/ming-image-02/pe-ab/cmp_o05_infographic_chart.png`、
`cmp_t01_text_poster_headline.png`（左 A 原始 / 右 B PE）。

**所以之前 §19 那份「32 例对比」确实是低估了 Ming**：图表这类结构化内容，
不跑 PE 时柱高是错的、文字也会跑偏；跑 PE 后才体现它「Figma 式按坐标出图」的能力。

### 21.4 对外的实际建议

| 场景 | 建议配置 |
| --- | --- |
| 结构化内容（图表/UI/信息图/多栏版面） | **必须跑 PE**（官方 system prompt + qwen3.8-flash/Ling），再 2048² |
| 追求 photographic 细节（建筑/材质/微距） | 换 **H3-Image**；Ming 在这类天生偏平滑 |
| 只要快 | 8 步 + TC0.4（省 30% 耗时，锐度只掉 10%） |
| 需要更细的 Ming 出图 | 上 **4096²**（§17.3 已证明原生细节是 2048 的 2.76 倍），但必须 12 步 |

## 22. 严重重影（虚影）的定位：**stage1 TP + TeaCache 的组合不可用**

### 22.1 出问题的图是什么条件

`cmp_best8_2048.png`（§15.3 用来报「最优档 14.2 s」的那张）条件如下：

| 项 | 值 |
| --- | --- |
| 分辨率 / seed / CFG | 2048×2048 / 42 / 1.0 |
| 步数 | **8** |
| 缓存 | **TeaCache, rel_l1_thresh=0.4** |
| 并行 | **stage0 TP2(dev 0,1) + stage1 TP2(dev 2,3)** |
| VAE | `vae_use_tiling` + `vae_use_slicing` 均开 |
| 提示词 | bench 用的植物海报 prompt |

画面症状：标题 "BOTANICAL STUDIES" 笔画被叠成**双影**，副标题整条糊成重影，
底部小字完全不可读。**我当时只取了它的耗时，没有检查画质，这是一处疏漏。**

### 22.2 四路对照定位（同一 prompt、同 seed、同 2048²）

| # | 配置 | 标题渲染 | 结论 |
| --- | --- | --- | --- |
| 1 | 2 卡 TP1 / 12 步 / 无 TC | 干净锐利 | 基线正常 |
| 2 | 4 卡 **SP2** / 8 步 / TC0.4 | **干净**，副标题 "Volume One" 正确 | 加速档在 SP 下安全 |
| 3 | 3 卡 **TP2** / 12 步 / 无 TC | **干净** | TP 本身没问题 |
| 4 | 4 卡 **TP2+TP2** / 8 步 / TC0.4 | **严重双影** | 组合有问题 |

对照图：`附件/ming-image-02/pe-ab/ghosting_4way.png`（上到下 = 上表 1→4）。

**结论**：

- **TP 路径本身是干净的**（第 3 行）——所以 §8.2 / §15.1 那些 TP 的耗时数字在画质上没问题。
- **SP2 下的加速档也是干净的**（第 2 行）——所以 §19 的 32 例（SP2+8步+TC）画质可信。
- **「stage1 TP × TeaCache」这个组合会出重影**（第 4 行）。

### 22.3 机理推测

TeaCache 的跳步判据是「相邻步 modulated input 的累计相对 L1 距离 < 阈值」。
TP 把隐藏维度/头切到各 rank，**每个 rank 在自己那一份上独立算 L1 并独立决定跳步**，
各 rank 的判据不一致时会跳过不同层/产生不一致的残差复用 → 表现为双影。
SP 走的是「序列切分 + attention 前 all-gather」，残差在 gather 后是全量，
各 rank 判据一致，所以不出现该问题。

这条机理**是我的推断，未在代码里逐行验证**；但四路对照已经把「哪种组合不能用」钉死了，
工程上按结论规避即可：**TeaCache 只和 SP 一起用，不要配 TP。**

### 22.4 对 §15.3 结论的更正

| 项 | 原来说法 | 更正后 |
| --- | --- | --- |
| 最优档 | 4 卡 TP2+TP2 + 8 步 + TC0.4，14.2 s | **4 卡 SP2 + 8 步 + TC0.4，13.7 s**（同 prompt 实测，且画质干净） |
| 速度 | 略快 0.5 s | SP2 档反而更快，且没有重影 |

即：**推荐档从 TP2 改成 SP2**，数值和画质都更优。`deploy-configs/.../ming_image_a100_fast.yaml` 这类
「TP + TeaCache」的组合应废弃。

### 22.5 教训（写给后续对比实验）

1. **锐度指标测不出重影**：四张图的 Laplacian 能量都落在 19.9–21.6（双影反而增加高频），
   所以 `sharpness` 只能判断「软/锐」，**判断不了「有没有伪影」**。
   结构类伪影必须**人眼看图**，或补一个「多尺度结构相似 vs 同 prompt 基线」的检查。
2. **报性能数字前必须先看那张图**。我这次只取耗时没看画质，把一张坏图当成了最优档。

## 23. 定案：现在的最优组合

综合 §8/§13/§15/§16/§19/§21/§22 的全部实测（延迟 + 画质双重验证），结论如下。

### 23.1 对外 2048×2048（推荐常驻）

**配置**：`deploy-configs/ming-image-02-a100/ming_image_a100_recommended.yaml`

| 组成 | 值 | 为什么 |
| --- | --- | --- |
| 并行 | stage0 **TP2**(dev 0,1) + stage1 **Ulysses SP2**(dev 2,3) | stage1 必须 SP：TP 叠 TeaCache 会双影（§22） |
| 步数 | **8** | 省 25%，2048² 下画质干净（32 例抽查 + 四路对照） |
| 缓存 | **TeaCache, rel_l1_thresh=0.4**（不能用默认 0.2，那对蒸馏模型等于没开） | 再省 16~18% |
| VAE | `vae_use_tiling` + `vae_use_slicing` 开 | 2048² 下留出显存余量（代价 +16% 延迟） |
| 分辨率 | 2048×2048（官方默认档） | 官方验证范围内 |
| 前处理 | **必须跑 PE**（官方 system prompt + qwen3.8-flash/Ling） | 否则图表柱高/坐标会错（§21.3） |

**实测**：单 prompt **13.7 s**；32 例异构提示词平均 **15.3 s**（12.6–16.2 s）。
PE 另加约 **12–40 s** 的 LLM 时间（MaaS `qwen3.8-flash`，4 条实测 12–38 s）。

### 23.2 4096×4096

同一份并行/缓存，但**步数必须回到 12**，且 `vae_use_tiling` 是硬前提：
`ming_image_a100_sp2_4k.yaml` → **128.3 s**，stage1 28.7 GiB/卡。
（8 步在 4K 会塌：硬边矩形 + 大面积糊，§16.4）

### 23.3 全配置速查表（2048²）

| 配置 | 延迟 | 画质 | 结论 |
| --- | --- | --- | --- |
| 2 卡 TP1 / 12 步 / 无 TC | 28.9 s | ✅ 基线 | 最保守，等价官方单卡验证口径 |
| 3 卡 TP2 / 12 步 / 无 TC | 26.5 s | ✅ 干净 | 少用一张卡，慢 8% |
| 4 卡 TP2+TP2 / 12 步 / 无 TC | 23.8 s | ✅ 干净 | 纯 TP 没问题，但收益有限 |
| **4 卡 SP2 / 8 步 / TC0.4** | **13.7 s** | ✅ 干净 | **推荐（对外 2048）** |
| 4 卡 SP2 / 12 步 / TC0.4 | 19.8 s | ✅（12 步下无 TC 已目视干净） | 想更稳的加速档 |
| 4 卡 TP2+TP2 / 8 步 / TC0.4 | 14.2 s | ❌ **双影** | **禁用** |
| 4 卡 SP2 / 8 步 / TC0.4 @4096 | 94.7 s | ❌ 塌 | **禁用**（4K 要 12 步） |

### 23.4 三条硬规则（踩过的坑，别重犯）

1. **TeaCache 只配 SP，不配 TP。** 组合会产生双影（§22）。
2. **4096² 必须 12 步 + VAE tiling。** 8 步塌；不开 tiling 在解码阶段 OOM（§12.1）。
3. **TeaCache 阈值必须 ≥0.4。** 默认 0.2 对 12 步 DMD 蒸馏模型零收益（§13.2）。

### 23.5 还有优化空间但未做

- `cfg_parallel` 用在**层分解**（CFG=2.0 有双分支，理论接近 2×）—— 唯一没试的明显机会。
- `vae_patch_parallel_size` 切 VAE 解码。
- DiT FP8 量化（省 ~6 GB，可能提速）。
- 用 Ming-Image 自己的数据**重拟合 TeaCache 系数**（同阈值下画质更好或更快）。

## 24. 推荐档落地 + 32 例复跑 + 「为什么 8 步 / TeaCache 是什么」

### 24.1 为什么是 8 步（而不是官方的 12）

官方推荐是 **12 步**，8 步是我们**实测出来的加速档**，依据三条：

1. **模型本身是 DMD 蒸馏权重**（模型页写明 "step9000 DMD"），短 schedule 有冗余；
   但官方并未背书更少步数，所以 8 步属**超纲用法**。
2. **2048² 下画质损失可量化且很小**：8 步 vs 12 步基线 **SSIM 0.9701 / PSNR 24.9 dB**，
   是所有加速方案里保真度最高的（对比：12 步+TC0.6 只有 0.9148）。
   耗时 28.9 → 21.7 s（−25%）。
3. **分辨率有边界**：1024² 8 步安全（4.5 vs 5.8 s）；**4096² 必须 12 步**
   （8 步会出现硬边矩形 + 大面积糊，§16.4）。

对外建议：2048² 用 8 步，但**上线前做一次业务侧验收**——SSIM 0.97 不等于肉眼无差，
文字位置/细节会有偏移；要求最保守就把 `num_inference_steps` 改回 12（同配置 19.8 s）。

### 24.2 TeaCache 是什么、原理

TeaCache = **Timestep-Embedding-Aware Cache**（时间步感知缓存）。

- **要解决的问题**：扩散采样每一步都要跑完整 DiT，但相邻两个 timestep 的输入非常接近，
  大量块级计算是重复的。
- **判据**：取「调制后的输入」（hidden states 过 norm + timestep 条件之后的那份张量），
  算它与上一步的 **L1 距离**；这个距离再乘一组**按模型标定的 5 项多项式系数**，
  用来近似「输出会变多少」；把缩放后的距离**累加**，与阈值 `rel_l1_thresh` 比较：
    - 小于阈值 → **整个 transformer 块跳过，直接复用上一步缓存的残差**；
    - 大于阈值 → 正常跑一遍，并刷新缓存。
- **实现方式**：**hook 拦截 transformer forward**，模型代码零改动；每种模型只需一个
  extractor（Ming-Image 通过继承 `ZImageTransformer2DModel` 自动复用 Z-Image 的 extractor，
  系数也是 Z-Image 那套）。内部还做 CFG 感知（正负分支各自缓存）与 CFG-parallel 兼容。
- **为什么默认阈值 0.2 在这个模型上等于没开**：Ming-Image-0.2 是 12 步蒸馏，
  相邻步变化大，累加距离一上来就超过 0.2，**永远不触发跳步**（实测 5.8→5.8 s、29.0→29.6 s）。
  提到 **0.4** 才开始跳：12 步下 28.9 → 24.2 s（−16%），叠加 8 步后进一步到 16.7 s。
- **硬约束**：**不能和 TP 一起用**（stage1 TP + TC 会产生严重双影，§22），只能配 SP。

### 24.3 测试环境已切到推荐档，32 例复跑

环境：`ming_image_a100_recommended.yaml`（stage0 TP2 + stage1 **SP2** + tiling + TC0.4 + 8 步）。
启动日志确认两个 SP rank 都挂上了缓存：

```text
TeaCache applied to Ming-Image variant=Design with rel_l1_thresh=0.4   (SP0 / SP1 各一条)
```text

32 例全量结果：**平均 15.5 s**（12.9–16.2 s），与上一轮（同配置，平均 15.3 s）一致。

**并且 32 张图与上一轮逐字节完全相同（32/32 md5 一致）** —— 同 seed 同配置下
这个组合是**完全确定性**的，可做回归基线。耗时差异只有 ±0.6 s 的测量噪声。

各分类平均耗时：

| 类别 | 例数 | 推荐档耗时 |
| --- | --- | --- |
| portrait | 6 | 15.9 s |
| style | 6 | 15.6 s |
| text | 7 | 15.2 s |
| product | 4 | 15.4 s |
| scene | 4 | 15.5 s |
| other | 5 | 15.3 s |
| **合计** | **32** | **15.5 s** |

## 25. 4 张问题图的因子归因：**元凶是 TeaCache（尤其叠加 8 步）**

用户指出 run 03（旧推荐档）里 4 张图有问题：`o05` 柱体虚影、`t01`/`t03` 有虚影、
`p06` 手指数量错误。之前我只看 760px 拼图就判「画质干净」，是**判断依据不足**，
这次全部按**原始 2048² 分辨率 1:1 裁切**重查。

### 25.1 单因子实验设计（4 台配置 × 同 4 条 prompt × seed 42 × 2048²）

| 组 | 步数 | TeaCache | VAE tiling | 用途 |
| --- | --- | --- | --- | --- |
| A | 12 | 关 | 关 | 官方基线 |
| B | **8** | 关 | 关 | 隔离「步数」 |
| C | 12 | **0.4** | 关 | 隔离「TC」 |
| D | **8** | **0.4** | 关 | 组合 |
| E | 8 | 0.4 | **开** | 隔离「tiling」（= 旧推荐档） |

### 25.2 结果（1:1 裁切目视，证据见附件）

#### t01 海报标题 / o05 柱体 / t03 UI 列表（虚影类）

| 组 | 表现 |
| --- | --- |
| A 12步 无TC | ✅ 锐利、笔画干净 |
| B **8步 无TC** | ✅ **锐利、干净** |
| C 12步+TC | ✅ 锐利、干净 |
| D **8步+TC** | ❌ **明显重影**（字形被高斯糊开、柱顶出现淡色叠影） |
| E 8步+TC+tile | ❌ 同 D（与 D 一致 → **tiling 无关**） |

#### p06 手部（解剖类）

| 组 | 表现 |
| --- | --- |
| A 12步 无TC | ✅ 四指可见、结构合理 |
| B **8步 无TC** | ✅ 结构合理、边缘干净 |
| C **12步+TC** | ❌ **多指 / 出现「悬空指甲」**（指甲后面没有对应手指） |
| D 8步+TC | ❌ 多指 + 边缘虚化 |

证据：`附件/ming-image-02/diag/fix_t01_text_poster_headline.png`（旧/新/官方三行对比）、
`factor_o05_4way.png`（A–D 四行）、`factor_p06_fingers.png`（手部 1:1）。

### 25.3 结论（三条，都很明确）

1. **8 步本身没问题**（B 组文字锐利、手部正常）。
2. **12 步 + TC 也没问题**（C 组文字/柱体干净）——但 **手部仍会出错**，
   说明 TC 的「跳步复用残差」会牺牲局部解剖细节，与步数无关。
3. **8 步 + TC 是最差组合**：既有 TC 的解剖问题，又叠加高频重影。
   **VAE tiling 与这些伪影无关**（D ≡ E）。

一句话：**TeaCache 只省约 20%，却引入「重影 + 多指」两类缺陷，对这个模型不划算。**

### 25.4 推荐档已改：8 步 + 无 TC + 关 tiling

`ming_image_a100_recommended.yaml` 已去掉 `cache_backend`、关掉 `vae_use_tiling`。
4 卡（stage0 TP2 + stage1 SP2）× 8 步 × 无缓存 × 无 tiling：

| 指标 | 旧推荐（8步+TC+tile） | **新推荐（8步 无TC 无tile）** | 官方 12 步 |
| --- | --- | --- | --- |
| 32 例平均耗时 | 15.5 s | **14.3 s** | —（4 例均值约 19.7 s） |
| 文字/柱体重影 | ❌ 有 | ✅ 无 | ✅ 无 |
| 手部解剖 | ❌ 多指 | ✅ 正常 | ✅ 正常 |
| stage1 单卡显存 | 16.5 GiB | 17.5 GiB | — |

**新推荐档既更快、也修掉了那 4 张图的问题。** 若某场景明确要 TC 的 16~20% 加速，
请至少用 12 步（避开重影），但要接受手部细节风险。

## 26. run 04 两张问题图：一个 12 步能解，一个**根本不是步数问题**

用户指出 run 04（8 步 / 无 TC / 无 tiling）里：
`o03_action_sports` 人物有问题、`t06_text_math_formula` 后面的 2 不清晰。

先做**复现**：同配置同 seed 重跑，两张都与 run 04 **md5 完全一致** →
缺陷是稳定可复现的模型行为，不是偶发。

### 26.1 o03 运动（人物结构）——**12 步能解决**

| 步数 | 表现 |
| --- | --- |
| 8 | ❌ 头部后方**多出一个「第二颗头」**（独立的头发轮廓 + 耳朵），肩颈结构也乱 |
| 12 | ✅ 头部单一正常、面部连贯、手臂结构合理 |

证据：`附件/ming-image-02/diag/cmp_o03_action_sports.png`（上 8 步 / 下 12 步）。
这是少步数下**解剖细节没有收敛**的典型表现。

### 26.2 t06 数学公式 ——**不是步数问题，是用例 prompt 自己写了 ASCII caret**

先说一个关键事实：这条用例的 prompt 原文是

```text
a photograph of a whiteboard with the equation E = mc^2 written in black marker, ...
```text

**它写的是 ASCII 的 `^2`，不是上标 `²`。** 模型是「照字面渲染」：

| prompt 写法 | 8 步 | 12 步 |
| --- | --- | --- |
| `E = mc^2`（caret，用例原样） | `= mc^Q` ❌ | `= mc^02` ❌ |
| `E = mc²`（Unicode 上标） | `= mc²` 正确但**多出一组重复的 "mc" 幽灵** | **`= mc²` 干净正确** ✅ |
| 文字描述「squared / raised superscript」 | `= en=s mc'c 2` 乱 ❌ | `= pu= mc 2` 乱 ❌ |

六组对照见 `附件/ming-image-02/diag/math_6way.png`。

**结论**：

1. **加步数不能修 t06** —— 12 步只是把 caret 更"如实"地画成一个 `0`，反而更像 `mc^02`。
2. 根因是**提示词用了 ASCII 记法**；模型对 `^` 没有「上标」语义。
3. **真正解法：提示词里直接写 Unicode 上标 `²`，并且配 12 步**（8 步会出重复幽灵，
   这也是少步数的又一处证据）。

### 26.3 可复用的规则（对所有公式/角标类需求）

- **别用 ASCII 记法**（`^2`、`x_1`、`sqrt()`），直接给 **Unicode 字符**（`²`、`₁`、`√`）。
- 也别用「用文字描述符号位置」的绕法——实测比直接给字符更差。
- 公式/上标这类**高频细节密集**的内容，**8 步不够**（会出现重复幽灵/ caret 变 0），请用 12 步。

### 26.4 对推荐档的影响

| 场景 | 建议 |
| --- | --- |
| 一般设计稿/海报，人工会复核 | 8 步（14.3 s）可用 |
| **含人物/解剖主体** | **用 12 步**（run 04 的 o03 已证明 8 步会多头） |
| **含公式/上标/小字密集排版** | **用 12 步 + 提示词写 Unicode 上标** |

也就是说 8 步的价值主要在「预览/批量草稿」，**对外成品建议默认 12 步**
（同配置 12 步在 4 卡 SP2 上约 19.8 s，仍比 2 卡官方配置的 28.9 s 快）。

## 27. 12 步全量 32 例（官方步数）实测

配置不变（4 卡：stage0 TP2 + stage1 SP2、无 TeaCache、无 VAE tiling、2048²、seed 42），
只把步数改回官方推荐的 **12**。存档：`suite/runs/05_ming-image_12step_noTC_notile/`。

### 27.1 耗时（8 步 vs 12 步，同配置同用例）

| 类别 | 例数 | 8 步 | **12 步** | 增幅 |
| --- | --- | --- | --- | --- |
| portrait | 6 | 15.3 s | 19.8 s | +29% |
| style | 6 | 14.3 s | 19.6 s | +37% |
| text | 7 | 13.9 s | 19.2 s | +39% |
| product | 4 | 14.0 s | 19.4 s | +39% |
| scene | 4 | 14.4 s | 19.8 s | +37% |
| other | 5 | 14.0 s | 19.4 s | +38% |
| **合计** | **32** | **14.3 s** | **19.5 s** | **+36%** |

即：**12 步比 8 步多花 36%（+5.2 s/张）**。

### 27.2 画质修复情况

| 用例 | 8 步 | 12 步 | 结论 |
| --- | --- | --- | --- |
| **o03 运动** | ❌ 头后多一颗头 | ✅ 头部正常 | **12 步修好** |
| p06 手部 | 结构偏乱 | ✅ 更连贯 | 12 步更好 |
| t01 海报 | ✅（无 TC 后已正常） | ✅ | 均可 |
| t03 UI | ✅ | ✅，列表更清晰 | 12 步略好 |
| o05 图表 | ✅ | ✅ | 均可 |
| **t06 公式** | ❌ `mc^Q` | ❌ `mc^02` | **两档都错**，根因是 prompt 写了 ASCII `^2`（§26.2），需改写成 `mc²` |

12 步的文本类整体更稳（t05 书封还多出了合理的铜版画人像细节），
唯一没修的是 t06 —— 那是提示词问题不是步数问题。

### 27.3 选型建议（最终）

| 用途 | 步数 | 2048² 耗时 | 说明 |
| --- | --- | --- | --- |
| 批量预览 / 内部草稿 | 8 | **14.3 s** | 大部分干净，但人物类可能多头、公式类更糊 |
| **对外成品（默认）** | **12** | **19.5 s** | 官方步数，人物/文字更稳；仍比 2 卡官方配置 28.9 s 快 33% |
| 4K | 12 | 128.3 s | 8 步在 4K 会塌（§16.4） |

**建议对外默认 12 步**；8 步仅用于预览。二者配置完全相同，只改
`default_sampling_params.num_inference_steps`，可随时切换。

已把 `ming_image_a100_recommended.yaml` 的默认值改为 **12 步**，并重启实例验证生效
（2048² 不传步数 23.3 s / 显式 8 步 12.5 s，首请求含预热）。

## 28. 手指问题：**是模型能力缺陷，步数/提示词都修不好**

用户指出 12 步（run 05）的 `p06_portrait_hands_closeup` 手指仍是错的。复核确认：
**12 步那张确实还有问题**（前手指头归属不清 + 右边缘多一片指甲）。

于是做了三组尝试（都是 12 步、2048²、无 TC、无 tiling）：

| 尝试 | 结果 | 证据 |
| --- | --- | --- |
| 原 prompt，seed 42 | ❌ 指头归属混乱、右侧多一片指甲 | `附件/.../diag/p06_12step_orig_s42.png` |
| 原 prompt，**换 seed 43** | ❌ **更糟**：杯柄上方出现一只**悬空的手指**（无手掌连接） | `p06_12step_orig_s43.png` |
| 原 prompt + **「每只手正好五指、解剖正确」** | ❌ **灾难性更差**：画出 **9~10 根手指**围成一圈 | `p06_12step_anatomy_prompt.png` |
| 对照：H3-Image（同 prompt、同 2048²） | ✅ 拇指在左、四指绕右，解剖成立（虽然只画了一只手） | `p06_h3image_maas.png` |

### 28.1 三条结论

1. **不是步数问题**：8 步、12 步都错（§26 已证 12 步只修好「多头」那种整体结构，修不了手指）。
2. **不是 seed 运气问题**：换 seed 只是换一种错法（悬空手指）。
3. **提示词里写「五指 / 解剖正确」会反向恶化** —— 模型把「fingers / nails」当成要画的**主体**，
   结果手指数暴增到 9~10 根。这是扩散模型手部失败里很典型的一类（`more fingers` 语义强化）。

#### 所以：Ming-Image 的手部是真实的能力短板，我们试过的手段都救不了。

### 28.2 工程上怎么规避

| 情形 | 做法 |
| --- | --- |
| 手/人像为主的画面 | **换 H3-Image**（实测解剖成立） |
| 必须用 Ming | 构图让手**小或被遮挡**（握杯、背手、拿小物件），避免「双手特写」这类大特写 |
| 已出图只有手坏 | 局部重绘（inpaint）或交给下游修，不要指望重跑 seed |
| 提示词 | **不要写"five fingers / anatomically correct"**，会反向恶化 |

### 28.3 这也修正了 §19 的一个说法

§19 我说「人像 Ming 略优」——那是基于**面部**（雀斑/皱纹/身份保持都很好）的判断。
**手部要单独拎出来：Ming 明显弱于 H3。** 人像类需求的正确结论是：
**脸部 Ming 更好，手部 H3 更好，整体做人物主体建议 H3。**

## 29. 层分解（Layer）对外协议定档

### 29.1 接口

层分解不是独立接口，是**同一两阶段管线换成 Layer 权重**。对外提供两层协议：

**业务层（OpenAI 图像风格，`ling_ui_adapter.py`）**

| 路由 | 方法 | 用途 |
| --- | --- | --- |
| `POST /v1/images/generations` | JSON | 文生图（Design 权重） |
| `POST /v1/images/edits` | multipart（`image[]` + `prompt` + `num_layers` …） | 层分解（Layer 权重） |

响应 `{"data": [{"b64_json": ...}, ...]}`，**长度 = 图层数 N**，每项一张 RGBA 透明 PNG。

**引擎原生层（`POST /v1/chat/completions`）**

`modalities: ["image"]` + `extra_body.num_layers`；`content` 返回数组，
**第 1 项是合成图，之后 N 项是图层**。引擎原生接口不裁剪合成图，适配器负责 `drop_first`。

### 29.2 层数由客户端决定

优先级：prompt 里 `number of layers: N` > 请求参数 `num_layers` > 默认值
（引擎 1、适配器 4）。底层 `_num_frames_per_prompt = num_layers + 1`，
**一次前向出 N+1 帧**；透明通道来自 RGBA VAE，不是抠图。

约束：Design（非 Layer）权重只支持 1 帧；Layer 任务 CFG **2.0**、12 步。

### 29.3 版本现状：当前锁 0.1-Layer，0.2-Layer 待发布

0.2 只出了 Design，官方 Layer 仍指向 `Ming-Image-0.1-Design-Layer`（65 GB）。
所以层分解链路是「0.2-Design 出草稿 + 0.1-Layer 拆层」，需要两个模型实例。

**代码里没有版本硬编码**：判定只看 `transformer/config.json` 的
`alignment_padding_mode="learned"` + `multi_frame_output=true`
（`vllm_omni/diffusion/data.py::_resolve_ming_pipeline_class`）。
因此 0.2-Layer 契约不变时**无需改代码**，只换 yaml 里的 checkpoint 路径。
0.2-Layer 落地后的检查清单（config 字段、mlp markers、帧数、重组误差、下载校验）
写在 `deploy-configs/ming-image-02-a100/README.md` 的 Layer 章节。

### 29.4 层数规划

层数超过内容实际分组数时模型会硬拆（如把纯色背景拆两层），重组误差反而上升。
应由 PE 先规划层结构再写进 prompt，而不是调用方随手传：纯海报 2–3 层、
UI 稿 4–6 层、复杂信息图约 6 层。实测 3/4/6 层均通过，4 层重组误差 1.05–1.21/255。

## 7. 待办

- [ ] 3.1 / 3.2 两个修复提 PR 到上游（当前只在本仓 + 运行环境里生效）。
- [ ] 换到与 vLLM 版本匹配的镜像后，重测 `regional` 编译能否开回来（当前关编译）。
- [ ] stage 0 38/40 GiB 没有余量：若要并发或更长提示，需要 80G 卡或给 `mllm/`
      上量化/offload。
- [x] 层分解（0.1-Design-Layer）已跑通，见 §9。
- [ ] Image editing（图生图 / 指令编辑）路径本次未单独测（层分解已覆盖参考图通路）。
- [ ] TP=2 的显存收益（36.5 → 32.1 GiB）可作为 2048² 贴边的缓解手段，但别指望提速。
- [ ] 多副本部署建议补一份 nginx/网关侧的路由说明（当前两副本各占端口）。
- [x] 透明物件层已解决，根因是提示词层序（见 §9.1），叠加自洽已量化（§9.2）。
- [x] `ling-ui-design` 字段级核对 + 适配层 + 跨节点端到端已跑通（见 §10）。
- [ ] 建议上游修 `/v1/images/edits` 绕过 `image_to_image_prompt_builder` 的问题（§10.2）。
- [x] `use_pe` / `get_assets` 由 agent 承担的替代方案已跑通（见 §11）。
- [ ] 若要把这条链交给非 agent 的纯 API 调用方，仍需在服务端实现 `use_pe`（§10.5）。
- [x] 4096² 已实测通过（220.3 s），但**必须开 VAE tiling**，否则解码阶段 OOM（§12）。
- [x] 三个 bug 已全部修复并在真机验证（§14）。
- [x] 优化空间已逐项实测（§13）：8 步 + TeaCache 0.4 = 2048² 从 28.9 s 到 16.7 s。
- [x] 多卡线性度已量化：2→4 卡只 1.22×，非线性的三个原因见 §15.1。
- [x] 全部叠加最优档：4 卡 + 8 步 + TeaCache 0.4，2048² 28.9 → **14.2 s**（§15.3）。
- [x] `regional` 编译已通过换 SDPA 后端跑通，但净收益≈0（§15.5），不再是待办。
- [x] Ulysses SP 可用且比 TP 快 18%（§16.2）；4096² 在 4 卡上 128.3 s（§16.3）。
- [ ] **4096² 不支持 8 步**（画质塌），减步数只对 1024²/2048² 成立（§16.4）。
- [x] 官方推荐档已核对：**4096 不在推荐范围**；官方四档实测原生出图（§17）。
- [ ] 4 卡 SP2 跑 4096² 还有显存余量，可试关 tiling 或 ulysses_degree=4（§16.5）。
- [x] 对外定档 2048、官方 12 步、32 例用例集复用、与 H3-Image 六例对比（§18）。
- [ ] **`cfg_parallel` 用在层分解**（CFG=2.0 有双分支）——未测但明显有空间。
- [x] 32 例全量对比已完成（§19），并更正了两处前轮误判（人像/文字）。
- [x] PE 已实现（官方 system prompt + MaaS qwen3.8-flash，4/4 合规 JSON，见 §20.2）。
- [x] 「虚化」已量化：Ming 高频细节平均为 H3 的 **0.46×**（建筑 0.21×），见 §20.3。
- [x] PE vs 原始的同 prompt A/B 已跑完（§21）：PE 不改锐度但显著修正结构化内容。
- [x] 虚化归因完成：加速档只掉 10% 锐度，主因是模型风格（§21.2）。
- [x] **严重重影定位：stage1 TP × TeaCache 组合不可用；推荐档改用 SP2（§22）**。
- [x] 4 张问题图已归因：**TeaCache 是元凶**（8步+TC 出重影，TC 12步也出多指），tiling 无关（§25）。
- [x] 推荐档改为 8步 + 无TC + 关tiling（32 例 14.3 s，问题图全修好）。
- [x] run 04 两张问题图归因：o03 靠 12 步修好；t06 根因是用例 prompt 写了 ASCII caret（§26）。
- [x] 12 步全量 32 例已跑（平均 19.5 s，比 8 步 +36%），存档为 run 05（§27）。
- [x] 手指问题已定性：**模型能力缺陷**，8/12 步都错、换 seed 只换错法、写「五指」反向恶化（§28）。
- [x] Layer 对外协议定档（§29）：OpenAI 图像风格 + chat 原生两层，层数由客户端决定。
- [ ] **Ming-Image-0.2-Layer 发布后**：按 README 清单验证，契约不变时只换 checkpoint 路径。
- [ ] 把用例集里所有 ASCII 记法（`^2` 等）改成 Unicode，再复跑 t06。
- [ ] 补一个能检出「双影/多指」的自动检查（锐度指标测不出，§22.5）。
- [ ] 官方透明背景固定前缀（§20.1）应回灌到层分解/抠图流程。
- [ ] `vae_patch_parallel_size` 切 VAE 解码——未测，2048²/4096² 收益可能可观。
- [ ] DiT FP8 / stage-0 量化未做。
