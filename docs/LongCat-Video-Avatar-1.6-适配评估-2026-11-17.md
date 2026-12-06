# LongCat-Video-Avatar-1.6 适配评估

- 评估日期：2026-11-17
- 评估对象：`meituan-longcat/LongCat-Video-Avatar-1.6`（ModelScope，2026-11-15 更新）
- 评估基线：本仓库 `vllm-omni`（`git log -1` = `33dedf99b`）与上游 `vllm-project/vllm-omni` main `76dc41d6de3f`（2026-11-17T10:25:04Z）
- 结论摘要：**未适配，且上游也未适配；1.5 与 1.6 网络结构完全一致，适配成本低（最小接入 ≈ 4 处代码改动），但要做到与官方默认质量对齐需要补 DMD/OPSD 按步混合。**

---

## 0. 后续进展（2026-11-17 晚更新）

本报告写完后，1.6 的适配已经落地（方案 B 的代码部分）：

- 版本路由：`model_type` 支持 `avatar-v1.5` / `avatar-v1.6`，未指定时按 checkpoint 布局自动判定（`lora/` vs `loraA/`+`loraB/`），显式值与布局冲突会报错。
- 双 LoRA：1.6 同时加载 `loraA`(DMD) 与 `loraB`(OPSD)，缺失时 `FileNotFoundError` 快速失败（不再静默跳过）。
- 按步混合：`mix_steps` / `mix_alpha` 走 `additional_config` 或请求级 `extra_args`，在 8 步蒸馏的每一步切换 DMD/OPSD 权重。
- 权重：`scripts/download_longcat_video_avatar_16.sh` 已把 1.6（含 bf16 与 int8 两套）与 `LongCat-Video` 底模下到 NFS 并完成 sha256 校验。
- 文档：新增 [`recipes/meituan-longcat/LongCat-Video-Avatar-1.6.md`](../recipes/meituan-longcat/LongCat-Video-Avatar-1.6.md)，支持矩阵与 recipe 索引已更新。
- 单测：`tests/diffusion/models/longcat_video/test_longcat_video_avatar.py` 增加版本判定与 mix 调度用例。
- 实测（2026-11-18，1× A100-PCIE 40GB，int8，480p，8 步）：AT2V / AI2V / AVC 两段续写全部出片；
  `mix_steps=4` 与 `mix_steps=0` 同 seed 输出平均像素差 38.7/255，证明按步混合真实生效；
  93 帧单段 164.9s、峰值 40.3GB（贴上限）。证据见 [`bench/lc16-a100-20261118/SUMMARY.md`](../bench/lc16-a100-20261118/SUMMARY.md)。
  40G 卡上 AVC 续写必须开 `offload_kv_cache=True` 或 `use_kv_cache=False`，默认 KV cache 会 OOM。
- 仍未做：与官方参考脚本同输入同 seed 的逐帧对比、唇音同步/身份一致性客观指标，以及官方 fp8/compile/FA3 那几项推理优化。

## 1. 结论

1. 本仓库和上游 **都只支持 LongCat-Video-Avatar-1.5**，1.6 没有任何代码、文档、recipe、测试覆盖。
2. 直接用 1.6 跑现有管线 **不会报错，但会静默降质**（见 §4 P0-3），这是最需要注意的一点，比抛异常更危险。
3. 结构层面 1.5 与 1.6 **完全同构**：DiT `config.json`、int8 `quantization_config.json` 逐字节相同；LoRA 张量数、形状、命名也完全一致。因此 transformer 代码无需改动，只需改版本路由、权重下载清单、LoRA 加载与按步混合。
4. 官方 1.6 新增的推理优化（FP8 / `compile_dit` / `compile_vae` / FA3 / `LONGCAT_A2A_WORKSPACE`）在 vllm-omni 侧没有对应开关；但 vllm-omni 侧另有等价或替代优化（int8 权重、CPU offload、BSA、KV cache、AVC 分段），不缺项但不对齐。

---

## 2. 核查范围与方法

| 检查项 | 结果 |
|---|---|
| 上游 main HEAD | `76dc41d6de3f`，2026-11-17T10:25:04Z（当日，非陈旧快照） |
| 上游 `pipeline_longcat_video_avatar.py` | 1929 行 / 82084 字节，与本仓库 **diff 为 0 行**；`avatar-v1.5` 硬编码 3 处 |
| 上游全仓库文件树 | 6265 个 blob，longcat 相关 15 个；recipe 只有 `recipes/meituan-longcat/LongCat-Video-Avatar-1.5.md` |
| 上游分支（287 个，分页全扫） | 名字含 `longcat` / `avatar` / `1.6` 的分支：**0** |
| 上游 PR/issue（标题含 LongCat，37 条） | 唯一接入 PR 为已合并 [`#4099`](https://github.com/vllm-project/vllm-omni/pull/4099)（1.5 at2v/ai2v）；1.6 无 issue、无 PR |
| 上游在开的相关 PR patch | [`#6209`](https://github.com/vllm-project/vllm-omni/pull/6209)（示例搬进 shared runner）仍写 `avatar-v1.5`；[`#6940`](https://github.com/vllm-project/vllm-omni/pull/6940)（BSA 加速）正文明确写 "LongCat-Video-Avatar-1.5 pipeline"；两者均无 `loraA/loraB`、`mix_steps`、`avatar-v1.6` |
| 上游 release | 最新 `v0.33.0rc1`（2026-11-04），早于 1.6 发布 |
| 追踪 issue [`#4016`](https://github.com/vllm-project/vllm-omni/issues/4016) | 仍 open，13 条评论全为 1.5 内容，无人提及 1.6 |
| GitHub code search | 需要认证，不可用；改用「文件树 + 逐文件抓取 grep」替代，覆盖全部 longcat 相关文件 |

---

## 3. 1.6 相对 1.5 的差异（官方说法 vs 权重事实）

### 3.1 官方模型卡要点

- 同一基础架构，两个任务 LoRA：`loraA/lora.safetensors`（DMD）、`loraB/lora.safetensors`（OPSD）。
- 新增按步混合：`--mix_steps=N` 时前 N 步为 `mix_alpha * DMD + (1 - mix_alpha) * OPSD`，剩余 `8 - N` 步仅 OPSD；默认 `--mix_steps=4 --mix_alpha=1.0`（即前 4 步纯 DMD、后 4 步纯 OPSD）。
- 官方示例传 `--model_type avatar-v1.6`，并可选 `--use_fp8`（Transformer Engine，与 `--use_int8` 互斥）、`--compile_dit/--compile_vae`、FA3（`enable_flashattn3`）、`LONGCAT_A2A_WORKSPACE=1`。
- 质量宣称：唇部动画更稳定、长视频（>10 分钟）自回归续写误差累积缓解、端到端推理更快。

### 3.2 权重事实（ModelScope API 实测）

| 项 | 1.5 | 1.6 | 判定 |
|---|---|---|---|
| 文件总数 | 65 | 64 | — |
| 差异文件 | `lora/dmd_lora.safetensors`、`assets/*` | `loraA/lora.safetensors`、`loraB/lora.safetensors` | **文件清单差异只在 LoRA 打包方式**（`base_model` 权重内容本身是重新训练的、不同；只是文件名与结构不变，详见 §3.3） |
| `base_model` / `base_model_int8` / `scheduler` / `whisper-large-v3` / `vocal_separator` | 同名同结构 | 同名同结构 | 下载清单可直接复用 |
| `base_model/config.json` | 39 行 | 逐字段相同（仅文件末尾换行差异） | **同构** |
| `base_model_int8/quantization_config.json` | `int8_per_channel_symmetric`，skip `final_layer.linear` | 完全相同 | int8 路径可直接复用 |
| LoRA 张量数 | 1152 | 1152 / 1152 | 完全一致 |
| `lora_down.weight` shape | `[128, 4096]` | `[128, 4096]` | dim=128 一致 |
| safetensors `__metadata__` | 空 | 空 | 同一导出流程 |

> 结论：vllm-omni 现有 `load_lora(path, key, lora_network_dim=128, lora_network_alpha=64)` 对 1.6 的 LoRA 文件**可直接加载**；且 `create_lora_network` 内部 `network.load_state_dict(lora_state_dict, strict=True)`，checkpoint 自带的 `alpha_scale` buffer 会覆盖结构侧 alpha，所以 alpha 参数不构成风险，`strict=True` 能过也反证了 key/shape 完全对齐。

### 3.3 「权重」到底在哪、为什么是 loraA / loraB

1.6 仓库一共 77.63 GB / 64 个文件，**DiT 主权重在 `base_model/`（6 个分片，31.71 GB，bf16，1608 个 key）**，量化版在 `base_model_int8/`（4 个分片，约 15.9 GB）。`loraA` / `loraB` 不是主权重，而是**蒸馏适配器**，各 2.5 GB / 630.7M 参数：

| 组件 | 体积 | 作用 |
|---|---|---|
| `base_model/` | 31.71 GB（6 分片） | DiT 全量权重（与 `LongCat-Video` 底模同构），提供基础生成能力 |
| `base_model_int8/` | ≈15.9 GB（4 分片） | 同一 DiT 的权重 INT8 量化版，`--use_int8` 走这条 |
| `whisper-large-v3/` | ≈3.0 GB | 音频编码器（音频条件） |
| `loraA/lora.safetensors` | 2.52 GB / 630.7M | DMD LoRA：少步蒸馏，负责前段结构收敛 |
| `loraB/lora.safetensors` | 2.52 GB / 630.7M | OPSD LoRA：负责后段细节/稳定性 |
| `vocal_separator/` | 67 MB | 人声分离（AVC 续写的音频对齐） |

适配器的挂载范围：**336 个线性层 = 48 个 block × 7 个子层**（`attn.qkv`、`attn.proj`、`cross_attn.q_linear`、`cross_attn.kv_linear`、`ffn.w1/w2/w3`），rank=128。因此单文件 1152 个张量 = 336 个 `lora_down` + 336 个 `alpha_scale` + 240 个 `lora_up` + 240 个 `lora_up.blocks.*`（`qkv` 按 3 段、`kv_linear` 按 2 段拆分输出维）。

**为什么拆成两个 LoRA 而不是合并成一份权重：**

1. 1.6 的核心机制是**按去噪阶段换蒸馏策略**（前 4 步 DMD、后 4 步 OPSD / 加权混合）。要能按步切换，两份适配器必须分开存、分开加载；合并进主权重就无法切换。
2. 底模跨任务共享（`LongCat-Video` 底模 + 不同任务适配器），蒸馏结果以适配器形式发布，底模只发一次，仓库体积与复用性都更好。
3. 这也解释了**为什么 1.5 早就不是「纯权重」**：vllm-omni 现有代码同样走「`base_model` + `lora/dmd_lora.safetensors`」两条路径加载（[`pipeline_longcat_video_avatar.py:594-620`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L594-L620)）。1.6 相对 1.5 的变化是**适配器从 1 个变 2 个**，加载机制本身没变——这正是「适配成本低」的依据。

> 澄清一个容易误读的点：§3.2 表里「文件清单差异只在 LoRA」说的是**文件名/打包方式**，不是说 1.6 的 `base_model` 权重没变。1.6 是重新训练的，`base_model/*.safetensors` 内容必然不同；但它与 1.5 **结构、config、量化配置完全一致**，所以 vllm-omni 侧的 `create_quantized_avatar_dit` / `create_full_precision_avatar_dit` / transformer 代码一行都不用改，只需要改版本路由与适配器加载。

---

## 4. 现有实现的能力边界与阻断点

### P0-1 版本白名单硬编码

[`pipeline_longcat_video_avatar.py:526-528`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L526-L528)

```python
self.model_type = str(additional_config.get("model_type") or "avatar-v1.5")
if self.model_type != "avatar-v1.5":
    raise NotImplementedError("LongCat-Video-Avatar native MVP only supports avatar-v1.5.")
```

症状：照官方习惯传 `model_type="avatar-v1.6"` 会直接 `NotImplementedError`；不传则默认 `avatar-v1.5` 通过校验（于是掩盖了下一条问题）。

### P0-2 权重下载清单不含 1.6 的 LoRA

[`pipeline_longcat_video_avatar.py:141-154`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L141-L154)

`_avatar_model_allow_patterns()` 只列了 `lora/dmd_lora.safetensors`，而 `_ensure_local_dir()` 在非本地目录时会按该列表 `snapshot_download`。症状：1.6 远程拉取时 `loraA/`、`loraB/` 根本不落地。

### P0-3 LoRA 路径硬编码 + 静默跳过（最危险）

[`pipeline_longcat_video_avatar.py:608-618`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L608-L618)

```python
if self.use_distill:
    lora_path = self.model_dir / "lora" / "dmd_lora.safetensors"
    if lora_path.exists():
        ...load_lora(...)
```

1.6 目录下没有 `lora/dmd_lora.safetensors`，`exists()` 为 False → LoRA 不加载、`enable_distill_lora` 保持 False，**但不报任何错**。同时 `use_distill=True` 会把采样强制成 8 步蒸馏 sigma、CFG=1.0（见 [`1773-1786`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L1773-L1786) 与 [`738-750`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L738-L750)）。「8 步蒸馏调度 + 没有蒸馏 LoRA」= 出片必然崩坏（糊、结构错乱、面部崩），且日志无异常，排查成本高。

### P1 DMD/OPSD 按步混合缺失

现状：单 LoRA 一次性 `enable_loras(["dmd"])`，整个 8 步用同一个 LoRA。1.6 默认需要前 4 步 DMD、后 4 步 OPSD。

有利条件：底层 transformer 已是多 LoRA 架构——[`longcat_video_avatar_transformer.py:1430-1471`](../vllm_omni/diffusion/models/longcat_video/longcat_video_avatar_transformer.py#L1430-L1471) 提供 `lora_dict` / `load_lora` / `enable_loras` / `_create_multi_lora_forward`，且 `_create_multi_lora_forward` 每次前向都读 `lora.multiplier * lora.alpha_scale`，`LoRAModule.multiplier` 是普通 Python 属性。**因此按步混合不需要重写融合逻辑，只需每步改 multiplier。**

### P2 推理优化开关缺失（不影响正确性，影响速度/显存）

| 官方 1.6 特性 | vllm-omni 现状 |
|---|---|
| `--use_fp8`（Transformer Engine，与 int8 互斥） | 无。`create_quantized_avatar_dit` 只支持权重 int8（[`1654-1667`](../vllm_omni/diffusion/models/longcat_video/longcat_video_avatar_transformer.py#L1654-L1667)） |
| `--compile_dit` / `--compile_vae` | 无 vLLM-Omni 层对应；依赖 `enforce_eager` 关闭时的通用编译路径，未针对 LongCat 验证 |
| FA3（`enable_flashattn3`） | 参数在 config 里被接收但未实际生效（走 vLLM attention backend），`base_model/config.json` 中两版均为 `enable_flashattn3: false` / `enable_flashattn2: true` |
| `LONGCAT_A2A_WORKSPACE`（CP all-to-all） | 不需要：本管线 CP 为 MVP 限制（`cp_split_hw=[1, 1]`），多卡 CP 尚未支持 |
| >10 分钟长视频误差控制 | 属权重质量改进，**无需代码变更**；AVC 续写路径（`num_segments` / `num_cond_frames`）已存在 |

### P3 元数据与文案

`_ensure_avatar_model_index()` 会往 `model_index.json` 写死 `"model_name": "LongCat-Video-Avatar-1.5"`（[`388-405`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L388-L405)），对 1.6 属于错误标注（功能无影响）。

---

## 5. 改造方案

### 方案 A：最小接入（可跑通，质量近似）

改动点（约 30 行）：

1. `model_type` 白名单扩为 `{"avatar-v1.5", "avatar-v1.6"}`，并把版本号落到 `self.model_version`。
2. `_avatar_model_allow_patterns()` 按版本返回：1.6 用 `loraA/*` + `loraB/*`，1.5 保持 `lora/dmd_lora.safetensors`。
3. `_load_components()` 里按版本选 distill LoRA 路径：1.6 → `loraB/lora.safetensors`（OPSD），1.5 → `lora/dmd_lora.safetensors`。
4. `_ensure_avatar_model_index()` 按版本写 `model_name`。
5. 同步 `examples/offline_inference/longcat_video/end2end.py`（`--model` 默认值与 `model_type` 改为由 `args.model` 推断）、`tests/e2e/offline_inference/test_longcat_video_avatar.py`、`tests/diffusion/models/longcat_video/test_longcat_video_avatar.py`。

效果：等价于官方 `--mix_steps=0`（全程 OPSD）的近似配置。**质量是否达到官方默认不可假设，必须实跑对比。**

风险：只加载 OPSD 会让前几步缺少 DMD 的结构收敛能力，可能出现运动幅度偏小或细节不稳；需与官方默认设置做主观+客观对比后再决定是否升级到方案 B。

### 方案 B：完整接入（推荐目标态）

在方案 A 基础上：

1. 同时 `load_lora(loraA, "dmd")` 与 `load_lora(loraB, "opsd")`，一次 `enable_loras(["dmd", "opsd"])`。

   > 注意：`enable_loras()` 会改写 `module.forward` 并把 LoRA 搬到设备（[`1440-1461`](../vllm_omni/diffusion/models/longcat_video/longcat_video_avatar_transformer.py#L1440-L1461)），**只能在初始化期调用一次**，不可在服务请求间反复切换。

2. 在采样循环里按步改 multiplier（不改结构）：

   ```python
   def _set_lora_mix(self, step_idx: int, mix_steps: int, mix_alpha: float) -> None:
       if step_idx < mix_steps:
           weights = {"dmd": mix_alpha, "opsd": 1.0 - mix_alpha}
       else:
           weights = {"dmd": 0.0, "opsd": 1.0}
       for key, w in weights.items():
           net = self.transformer.lora_dict[key]
           net.multiplier = w
           for lora in net.loras:
               lora.multiplier = w
   ```

3. `additional_config` 新增 `mix_steps`（默认 4）、`mix_alpha`（默认 1.0），并在 `use_distill` 强制 `steps=8` 的分支里断言 `0 <= mix_steps <= 8`。

4. 显存：两个 LoRA 同时常驻（各 1152 张量，dim=128，量级很小），对 80GB 无实质影响；但 int8 模式下要确认 `LoRAModule` 对 `QuantizedLinear` 的挂载在双 LoRA 下不重复包裹 forward（`_create_multi_lora_forward` 已按 module 聚合 `module_loras`，逻辑上安全，需实测）。

### 方案 C：上游化（长期）

1. 先开 issue `[New Model]: meituan-longcat/LongCat-Video-Avatar-1.6`（模板与 #4016 一致），正文附 §3.2 的权重事实表与 §4 的阻断点，说明同构、低风险。
2. 再提 PR，参照 #4099 的落地方式（recipe + 示例 + e2e + 单元测试）。CI 显存需求与 1.5 相同（1×H100 80GB，int8）。

---

## 6. 需要同步修改的位置清单

| 文件 | 位置 | 内容 |
|---|---|---|
| `vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py` | L141-154 / L388-405 / L526-528 / L608-618 / L1773-1786 | 版本路由、下载清单、LoRA 加载、mix 参数 |
| `examples/offline_inference/longcat_video/end2end.py` | L29（默认模型）、L223（`model_type`） | 支持 `--model` 驱动 `model_type`，新增 `--mix-steps/--mix-alpha` |
| `tests/e2e/offline_inference/test_longcat_video_avatar.py` | L21（`MODEL`）、L90（`model_type`） | 参数化 1.5/1.6 |
| `tests/diffusion/models/longcat_video/test_longcat_video_avatar.py` | 全文 | 双 LoRA 加载 + mix 断言 |
| `recipes/meituan-longcat/LongCat-Video-Avatar-1.5.md` | 全文 | 拆出 `...-1.6.md`，或改为「1.5/1.6 通用 recipe」并写清差异 |
| `docs/models/supported_models.md` | L69 | 支持矩阵新增 1.6 行 |
| `docs/user_guide/diffusion_features.md` | L204 | 特性矩阵新增 1.6 行 |
| `recipes/README.md` | L75 | recipe 索引新增 1.6 |
| `vllm_omni/diffusion/registry.py` / `model_metadata.py` | L194-198 / L165 | 若新增独立 pipeline 类名才需要改；**按同构结论不建议新增类名，复用 `LongCatVideoAvatarPipeline` 即可** |

---

## 7. 验证计划

1. **加载冒烟**：`model_type=avatar-v1.6`，int8 与 full precision 各一次，确认 `lora_dict` 含 `dmd`/`opsd`、`active_loras` 正确、无 `strict=True` 报错。
2. **单段出片**：官方 `single_example_1.json`（at2v / ai2v），480p、93 帧、8 步，与 1.5 同 seed 同输入各出一版，人工对比唇音同步、口型自然度、面部稳定性。
3. **长视频 AVC**：`--num-segments 5`（≈18s）与 `auto` 覆盖整段音频，检查跨段身份一致性、误差累积（1.6 的重点卖点）。
4. **多人 AI2V**：`multi_example_1.json`，检查 speaker mask 与 `audio_type` 解析未回归。
5. **回归**：跑 1.5 的既有 e2e 与单测，确认版本路由未破坏旧路径。
6. **性能**：int8 + 8 步下测量 93 帧单段耗时与峰值显存，与 1.5 基线对比（判断是否需要方案 B 之外再补 fp8/compile）。

---

## 8. 风险与未验证项

| 风险 | 说明 | 缓解 |
|---|---|---|
| `base_model` 权重未经实测 | 结构相同 ≠ 权重可无损加载；1.6 是重新训练，`base_model/` 二进制内容必然不同 | 首轮加载即验证 `load_state_dict` 无 missing/unexpected key；int8 的 `weight_scale` 形状需与 `QuantizedLinear` 匹配 |
| 单 LoRA（OPSD）近似性未知 | 官方默认用 DMD 前 4 步；只跑 OPSD 可能掉质量 | 先出对比样片，再决定是否直接上方案 B |
| `mix_alpha` 语义对齐 | 官方是「加权混合两个 LoRA 的输出」；本方案通过 per-step multiplier 实现，数学上等价于线性组合，但需确认官方是否对 sigma/CFG 另有调整 | 复读官方 `run_demo_avatar_single_audio_to_video.py` 实现后对齐 |
| 双 LoRA 显存与量化交互 | int8 下 `QuantizedLinear` + 双 LoRA 的 forward 包装 | 单测覆盖 + 显存实测 |
| 上游无 roadmap | 1.6 发布仅 2 天，无人开 issue；若我们自行改造，将来上游合入时会有 rebase 成本 | 改动尽量收敛在 `_avatar_model_allow_patterns` / LoRA 选择 / mix 三处，便于替换 |

---

## 9. 工作量估算

| 工作项 | 人日 |
|---|---|
| 方案 A 代码 + 示例/测试同步 | 0.5 |
| 方案 B 按步混合 + 双 LoRA + 单测 | 1.0 ~ 1.5 |
| 文档 / recipe / 支持矩阵 | 0.5 |
| 验证（单段、长视频、多人、回归、性能） | 1.0 ~ 2.0（含排队等 GPU） |
| 上游 issue + PR 准备（可选） | 0.5 |
| **合计** | **约 3 ~ 4.5 人日**（含验证） |

---

## 10. 附：核查复现命令

```bash
# 上游 main 定位与文件对比
curl -s https://api.github.com/repos/vllm-project/vllm-omni/commits/main | jq -r '.sha, .commit.author.date'
curl -s "https://api.github.com/repos/vllm-project/vllm-omni/contents/vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py?ref=main" \
  | jq -r .content | base64 -d > /tmp/up_pipe.py
diff -u /tmp/up_pipe.py vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py

# 上游是否有 1.6 的 issue / PR / 分支
curl -s "https://api.github.com/search/issues?q=repo:vllm-project/vllm-omni+avatar-1.6&per_page=30" | jq -r '.total_count'
curl -s "https://api.github.com/repos/vllm-project/vllm-omni/branches?per_page=100&page=1" | jq -r '.[].name' | grep -iE 'longcat|avatar|1\.6'

# 两版权重文件清单与配置对比（ModelScope API）
for v in 1.5 1.6; do
  curl -s "https://modelscope.cn/api/v1/models/meituan-longcat/LongCat-Video-Avatar-$v/repo/files?Recursive=true&Revision=master" \
    | jq -r '.Data.Files[].Path' | sort > /tmp/files_$v.txt
done
diff /tmp/files_1.5.txt /tmp/files_1.6.txt
```
