# MiniMax-H3 HyperFlow（8 步 LoRA）接入手册

> 面向执行者（人或 agent）。目标：在 vLLM-Omni 里跑通 Video Rebirth 的
> `VideoRebirthAI/hyperflow` 8 步 LoRA，并在 4×A100-40G 上与现网 Pika 6 步、
> 官方基座做同 seed 对比。
>
> **范围**：只做 hyperflow（LoRA）。**hyperflow-h3-flash（14B 剪枝+INT8）不在本册范围内**
> —— 那是换一个模型，需要新的 transformer 实现，已单独评估并搁置。
>
> 状态：**已端到端跑通并出片**（2026-11-30，gpu33/4×A100-40G）。
> 引擎能力（§4.1–4.4）、烘焙工具、两份 partition 烘+组装、§4.5 命名 bug 修复、
> AdaLN cache 自动关闭均已完成；**首次真机生成成功**：1344×768 / 124 帧 / 5.175 s
>
> + 32 kHz 立体声，峰值 19.7 GiB/卡，墙钟约 100 s（§13）。
> 测试：CPU 59 + GPU 5 = 64 passed，既有 5 个 H3 测试文件零回归。
> **建议后续**：ref2va partition 同样跑一次出片烟雾；按 §7 做双节点时间对齐的三方 A/B
> （8 步 hyperflow vs 现网 Pika 6 步 vs 基座 49 步）并做盲评。最后更新 2026-11-30。

---

## 1. 一句话结论

**这份权重不是一个能"离线烘进去"的普通 LoRA。** 632 个张量里 4 个打向
`endpoint_time_embedder`，而这个模块在官方底座里**不存在**——它是运行时用
`deepcopy(time_embedder)` 造出来的。所以必须先在引擎里落地 dual-time (t, r)
条件注入，烘焙才有意义。

引擎侧一共只有 **4 处改动**，但其中第 1 处是真正的架构新增（见 §4）。

---

## 2. 权重事实（已核实，不是读介绍页）

`minimax_h3_hyperflow_8step_v1.0.safetensors`，本地已落地：

| 项 | 值 | 来源 |
|---|---|---|
| 大小 / 张量 | 2,795,328,008 B / 632 tensors | 魔搭 API + 本地实算 |
| sha256 | `9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447` | 三方一致：魔搭 API / range 读 header 的 `X-Linked-Etag` / hf-mirror LFS oid |
| 模块数 | **316** = 50 blocks×6 + 2 refiner×6 + 2 time_embedder + 2 endpoint_time_embedder | header |
| rank / alpha | 256 / 256 → **融合缩放 1.0** | metadata `lora_rank`/`lora_alpha` |
| sigma 网格 | `[1, .931506, .839236, .703462, .5, .296538, .160764, .068494, 0]` → **8 NFE** | metadata `hyperflow_sigmas` |
| gate | **0.25** | metadata `hyperflow_gate` |
| shift | video **12.0** / audio **3.0** | metadata |
| dtype | 624 BF16 + 8 F32（两个 embedder 是 F32） | header |
| 基座 | `MiniMaxAI/MiniMax-H3` @ `83db0c0e` | metadata |

**基座不需要下载**（已核）：我们 `MiniMax-H3/transformer` 的 shard-00001 实算
sha256 = `2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028`，
与 HF 上 `42ed227e` 和 `83db0c0e` 两版的 14 个 shard 的 LFS oid 逐个一致。
即**基座没漂移**。

本地路径（`/nfs-models/wuhanjisuan894/models/`）：

+ `MiniMax-H3-HyperFlow-LoRA/` —— 本权重 + LICENSE/NOTICE
+ `MiniMax-H3/` —— **顶层 diffusers 布局**：`transformer/`（FL2VA）+ `transformer_ref/`
  （Ref2VA）各 62 GB、638 tensors、`transformer_blocks.N.attn.to_q` +
  `time_embedder.linear_1/.linear_2` 命名。这正是 metadata 里
  `compatible_subfolders=["transformer","transformer_ref"]`。

+ `MiniMax-H3/FL2VA/`、`MiniMax-H3/Ref2VA/` —— 我们转换过的**分区格式**（535 tensors，
  `blocks.N.attn.qkv_proj` + `time_embedder.proj_in/proj_out`），线上在用。

⚠️ 两个目录的命名空间不同，别混：LoRA 的 key 对**顶层 diffusers** 是 1:1，对
`FL2VA/` 那套需要一串映射（§5）。

---

## 3. 数学契约（逐字对照上游 reference）

上游 `github.com/Video-Rebirth/hyperflow` 的 `src/hyperflow_h3/embedder.py`
（Apache-2.0，下面的式子与注释都出自该文件）：

```text
out = emb_t(t) + gate * (emb_r(r) - emb_t(t))
```

要点，逐条：

1. **不是替换 timestep，是加一路。** 官方底座条件在"点 t"上，HyperFlow 条件在"区间
   (t, r)"上。`base` = 原 `time_embedder`（之后挂 LoRA），`endpoint` = 它的
   `deepcopy`（挂另一份 LoRA），`gate` 来自 metadata。

2. **`endpoint` 必须在注入 LoRA 之前 deepcopy**。所以构造顺序是：先 copy 出
   endpoint，再分别往 base / endpoint 上挂各自的 LoRA。

3. **步长终点** `r_i = 1 - sigma_{i+1}`（H3 走 `t = 1 - sigma` 轴，`t=1` 是干净）。
   落盘在 `schedule.py::endpoints_from_sigmas`：`return 1.0 - sigmas[1:]`。

4. **每条 row 各有自己的 (t, r)**。H3 是 packed sequence（text / 条件行 / 音频 /
   视频过同一次 forward），配对规则在 `schedule.py::build_row_time_pairs`：

   + 生成视频行：`(t_video, r_video)`；text 行跟着视频走；
   + 生成音频行：`(t_audio, r_audio)`，独立调度；
   + **视觉条件行（fl2va 关键帧 / ref2va 图像与视频参考）钉在噪声增强水平，且
     `r == t`**——锚点无处可去；

   + ref2va 的音频参考行不参与加噪：`t == r == 1.0`。
5. **endpoint 顺序必须与 `unique_timesteps` 一一对应**。上游对此有硬校验：
   `endpoint.shape[0] != sample.shape[0]` 直接抛错。
   注意我们的 DiT 用的是**去重后**的 `unique_timesteps`（`minimax_h3_transformer.py`
   里 `_embed()` 的入参），不是逐 row 的 timestep 张量——endpoint 也必须按
   **去重后的** (t,r) 对给。

6. `passthrough=True` 把模块变回官方单时间 embedder（忽略 r），配合关掉 LoRA 就是
   **逐位等于基座**。这是 `disable_hyperflow` 的实现方式，也是我们做 A/B 的依据。

### 我们这边更简单

上游 reference 需要 `time_proj` 是独立模块（diffusers 的 `Timesteps`，无参数）。
**我们的 `MiniMaxH3TimeEmbedder.forward(t)` 直接吃原始 timestep，内部自己做
sinusoidal → `proj_in` → SiLU → `proj_out`**（`minimax_h3_transformer.py:464-491`）。

所以不需要 copy `time_proj`，直接：

```python
t_emb = base(t)                                  # 原 embedder，raw timestep
r_emb = endpoint(r)                              # deepcopy 出来的同构 embedder，raw timestep
return t_emb + gate * (r_emb - t_emb)            # 全程 fp32
```

精度上等价：上游是 `time_proj(r)` 在 fp32 → `.to(sample.dtype)` → `endpoint(...)`；
我们的 embedder 内部 sinusoidal 本来就是 fp32、`proj_in/out` 的 `params_dtype` 也是
fp32（见 `MINIMAX_H3_FP32_PARAM_NAMES`）。

---

## 4. 引擎改动清单（4 处）

### 4.1 新增 `MiniMaxH3TwoTimeEmbedder`（架构新增）✅ 已实现

位置：`vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py`，
紧邻 `MiniMaxH3TimeEmbedder`（:423 之后）。单测：
`tests/diffusion/models/minimax_h3/test_minimax_h3_two_time.py`（13 项）。

实现时落定的两条约束，后来者别改：

1. **`wrap()` 必须在基座权重加载之后、任何 adapter 注入之前调用。** endpoint 是
   `deepcopy(base)` 的快照；晚拷会把 adapter 的 delta 一起拷进去。同时——
   权重加载是按**名字**匹配 `MINIMAX_H3_FP32_PARAM_NAMES`（含
   `time_embedder.proj_in.weight` 等，见 :190/:1846），包了 wrapper 之后路径会变成
   `time_embedder.base.proj_in.*`，名字就对不上了。先加载、后包装，这条链才不破。

2. **`proj_in` / `proj_out` / `adaln_rank` 必须是转发到 `base` 的 property。**
   全仓从 `time_embedder` 上读的属性只有这三个（外加 `.parameters()` / `.to()`，
   这两个 wrapper 天然有）；其中 `pipeline_minimax_h3.py:2281` 直接摸
   `component.time_embedder.proj_in/proj_out` 做 AdaLN sidecar 校验。

3. **不能用 `copy.deepcopy` 造 endpoint —— 上游 reference 的写法在我们这里直接抛错。**
   vLLM 的 `BasevLLMParameter.__deepcopy__` 会调 `type(self)(...)` 传 3 个位置参数，
   而它的 `__new__` 只收 2 个：

   ```text
   TypeError: BasevLLMParameter.__new__() takes 2 positional arguments but 3 were given
   ```

   上游能用 `copy.deepcopy(current)` 是因为它复制的是普通 `nn.Parameter`。
   **这是我们第一处"照抄上游会挂"的地方**，是 stub 单测发现不了、只有真 embedder
   集成测试才暴露的。
   替代做法（`:func:`_build_endpoint_embedder``）：新建一个同 arch 的
   `MiniMaxH3TimeEmbedder` 再 `load_state_dict(base.state_dict())`。
   实测**值逐个相等、且完全独立**（改 base 不影响 endpoint）；`state_dict` 的 key
   仍是 `proj_in.*` / `proj_out.*`，prefix 只是记账用。

契约：

```python
class MiniMaxH3TwoTimeEmbedder(nn.Module):
    def __init__(self, base: nn.Module, endpoint: nn.Module, gate: float) -> None: ...
    # 必须保留 linear_1/linear_2（或 proj_in/proj_out）属性可达：
    # 官方 forward 会读 time_embedder.<x>.weight.dtype 决定 temb 的 dtype。
    @property
    def proj_in(self) -> nn.Module: return self.base.proj_in
    @property
    def proj_out(self) -> nn.Module: return self.base.proj_out
    def set_endpoint(self, endpoint_timesteps: torch.Tensor | None) -> None: ...
    @contextmanager
    def endpoint_context(self, endpoint_timesteps: torch.Tensor) -> Iterator[None]: ...
    def forward(self, t: torch.Tensor) -> torch.Tensor: ...
```

三条硬要求（抄上游的防御，别省）：

1. `endpoint is None` → **必须抛错**，不能静默退化成单时间。上游原话：
   *"the module refuses to run without them so the official loop cannot silently
   produce single-time outputs from a two-time adapter."* 静默退化出的片"能看但不对"，
   比崩更危险。

2. `endpoint.shape[0] != t.shape[0]` → 抛错，报清楚"每条 distinct timestep 要一个 endpoint"。
3. `passthrough` 开关 + `endpoint_context` 用 `try/finally` 清空，异常也不能漏。

⚠️ **ADaLN-pruned 底座不支持**：`adaln_rank is not None` 时 `time_embedder` 只有一张
`table`、没有 `proj_in/proj_out`（见 :431-443），两路 embedder 无从构造。构造时直接报错，
不要试图兼容——HyperFlow 的基座就是官方未剪枝版。

### 4.2 DiT 前向收 `endpoint_timesteps` ✅ 已实现

+ `_FORWARD_SUPPORTED_KWARGS`（:280）加 `"endpoint_timesteps"`。这个集合是**严格契约**，
  漏加就 `TypeError`。

+ `_embed()`（:1991）签名加 `endpoint_timesteps`，把 `t_emb = self.time_embedder(unique_timesteps)`
  改成走 `endpoint_context`，或者在 forward 里包一层 context manager 再调 `_embed`。
  后者更好：`_embed` 只返回 `t_emb`，语义不变。

+ **optional**：未启用 two-time 时该 kwarg 必须是 `None` 且行为逐位不变（回归红线）。

### 4.3 denoise loop 逐步算 endpoint ✅ 已实现

位置：`vllm_omni/diffusion/models/minimax_h3/denoise_loop.py`（step 调用点）。

需要：

1. 从既有的 `base_schedule`（`DMD2SigmaSchedule`）算出**已 shift** 的 video/audio
   sigmas——我们已经有 `minimax_h3_time_shift_sigmas(...)`
   （定义在 `time_request.py:123`，`pipeline_minimax_h3.py:3229/3234` 在调用），
   公式 `s*u/(1+(s-1)u)` 与上游 `shift_sigmas` 一致。

2. `endpoints = 1 - sigmas[1:]`。
3. 按 §3 第 4 条的钉行规则构造 per-row (t, r)，再**按 unique 去重**得到
   `(unique_timesteps, endpoint_timesteps, inverse_indices)`。

⚠️ 现有的条件行逻辑在 `pipeline_minimax_h3.py` 里已经算好了 `unique_timesteps` 和
`inverse_indices`。**不要重写一套配对逻辑**，而是在同一处同时算出 endpoint 并复用
同一个去重结果——两套去重一旦不一致，`shape[0]` 校验会炸（或更糟：形状凑巧相等，
静默错配）。

### 4.4 config / metadata 开关 + ADaLN cache 失效 ✅ 已实现

+ 开关从 `model_index.json` 的 `_minimax_h3` 读，**不要**用环境变量（现网 stage env
  会被丢，见 `docs/实验报告/MiniMax-H3-GPUStack-生产部署档.md` §3.2）。建议字段：
  ```json
  "_minimax_h3": {
    "partition": "fl2va",
    "tasks": ["t2va", "fl2va"],
    "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
    "base_schedule": [1, .931506, .839236, .703462, .5, .296538, .160764, .068494, 0],
    "two_time": {"gate": 0.25}
  }
  ```

+ **ADaLN cache 必须关掉或换 key**。`adaln_cache.py` 把 `adaln_proj` 的投影按
  *timestep* 预算好（`timestep_plans()` 从 `schedule` 契约生成、manifest 里逐位校验）。
  two-time 之后 `t_emb` 变成 `(t, r)` 的函数，同一 t 在不同 r 下投影不同——
  **沿用旧 cache 会静默给出错误结果**，而且因为形状完全对得上，跑起来不报错。
  启用 two-time 时对 fl2va/ref2va 一律 `enable_adaln_cache=False`。

+ `model_index` 里的 `base_schedule` 一旦存在，现有的步数守卫
  （`pipeline_minimax_h3.py:2329-2336`）就会把 NFE 钉在 8，请求传别的值直接 400。
  这正好是我们要的语义，**不用改**。但要注意 §7 那条 `sampler` 限制。

---

### 4.5 曾经的阻塞 bug：装 two-time 会改掉 released embedder 的参数名 ✅ 已修复

#### 这是第六轮真机加载测试抓出来的，此前的 stub 单测完全没有覆盖到

`MiniMaxH3TwoTimeEmbedder` 目前把 released embedder 当作 `base` **子模块**持有，
于是参数路径整体多了一层：

```text
装之前： time_embedder.proj_in.weight
装之后： time_embedder.base.proj_in.weight   ← 原来的名字没了
```

而 checkpoint 里（官方底座、以及我们烘出来的 HyperFlow partition）**都仍然写**
`time_embedder.proj_in.weight`。原生（partition）布局的 `load_weights` 对未知名字
**只 warning + skip**，所以后果是：

> 整个 released embedder 的 4 个张量被静默跳过，模型用随机初始化的 time embedder
> 出片 —— 不报错、不崩，只是错。

2026-11-30 在真 DiT 上实测确认（`--gpus` 容器内）：

```text
BEFORE two-time: ['time_embedder.proj_in.weight', 'time_embedder.proj_out.weight', ...]
AFTER  two-time: ['time_embedder.base.proj_in.weight', 'time_embedder.endpoint.proj_in.weight', ...]
present in wrapped model? False
```

**修法（已落地）**：wrapper 不再把 released 包成 `base`，而是**收养它的子模块** ——
把 `proj_in` / `proj_out` 直接挂到 wrapper 自己身上，endpoint 挂在
`endpoint.proj_in/proj_out`。这样参数名保持

```text
time_embedder.proj_in.weight            ← 不变，checkpoint 直接对上
time_embedder.endpoint.proj_in.weight   ← 新增，烘焙产物提供
```

配套改动：`MiniMaxH3TimeEmbedder.forward` 里把 sinusoidal 与投影抽成可复用的小方法，
让 wrapper 与 endpoint 共用；`_build_endpoint_embedder` 改为接受"已构造的 endpoint"
而不是包一层。单测里所有引用 `.base.` 的断言要跟着改。

**修复验证（2026-11-30）**：

| 验证 | 结果 |
|---|---|
| 真 DiT 上 `enable_two_time` 后的参数名 | `time_embedder.proj_in.weight` **保持不变**，新增 `time_embedder.endpoint.*` |
| 真 DiT 走 `load_weights` + `post_load_weights` | 5 passed（含原先 xfail 的那条） |
| 投影函数重构 vs 基线逐元素对比 | **bitwise identical，max abs diff = 0.0** |
| 既有 5 个 H3 测试文件回归 | 失败 ID 集合 57 条，与基线 `diff` 为空 |
| CPU 套件 | 56 passed（连跑三次一致） |

自锁已按设计生效：修好后那条测试 XPASS，`strict=True` 把它变成失败，我据此摘掉了
`xfail` 标记。**这个自锁模式值得沿用** —— 已知 bug 用 `xfail(strict=True)` 记着，
比写一句 TODO 可靠得多。

## 5. 权重落位表

62.5% 的映射我们**已经有了**。`minimax_h3_transformer.py:243-252` 的
diffusers→分区映射表已经覆盖：

| LoRA key 前缀 | 我们的模块名 | 现状 |
|---|---|---|
| `transformer_blocks.N.*` | `blocks.N.*` | ✅ 已有 |
| `token_refiner.refiner_blocks.N.*` | `token_refiner.blocks.N.*` | ✅ 已有 |
| `*.attn.to_out.0.*` | `*.attn.out_proj.*` | ✅ 已有 |
| `*.ff.net.0.proj.*` | `*.mlp.fc1.*` | ✅ 已有 |
| `*.ff.net.2.*` | `*.mlp.fc2.*` | ✅ 已有 |
| `time_embedder.linear_1.*` | `time_embedder.proj_in.*` | ✅ 已有（:243） |
| `time_embedder.linear_2.*` | `time_embedder.proj_out.*` | ✅ 已有（:244） |
| **`endpoint_time_embedder.linear_{1,2}.*`** | **`time_embedder.endpoint.proj_{in,out}.*`** | ❌ **新增** |
| `*.attn.to_{q,k,v}.*` | 需并进融合的 `*.attn.qkv_proj` | ⚠️ 有现成逻辑，见下 |

**QKV 合并**：我们的 `attn.qkv_proj` 是融合+grouped 布局，diffusers 是分开的
q/k/v。`bake_turbo_lora.py` 已经有「QKV per-head 交错」的处理，
`npu/lora.py::_pack_h3_native_qkv` 也有 `_reorder_grouped_qkv_to_qkv`，可复用。
⚠️ **不要照抄 native 那条**：native 契约是 `qkv_layout=grouped` 且 rank 64，
HyperFlow 是 diffusers 的分离 q/k/v、rank 256。语义不同，只借写法不借常量。

**两个 embedder 的 LoRA 是满秩的**：`linear_1` 的 `A` 是 `[256, 256]`，
输入维正好也是 256 → `B@A` 是 `[5376, 256]`，跟 `proj_in.weight` **同形**。
即：**不是低秩小扰动，是满秩替换**。所以 endpoint 的构造只能是
`deepcopy(base) + scale·B@A`，不能用常规 LoRA 推理优化去"省掉"这个乘。

---

## 6. 交付路径：两条，分阶段用

| | A. 离线烘成 partition | B. 运行时挂 adapter |
|---|---|---|
| 能否配合现网 `enable_cpu_offload: true` | ✅ 可以 | ❌ **不行**——动态 LoRA 在 DiT model-level / layerwise offload 下被显式拒绝（`pipeline_minimax_h3.py:1486-1516` 的 `unsupported_offload_mode`） |
| 与现有生产流程一致 | ✅ 跟 Turbo/Pika 一样是"权重即服务" | ❌ 需改 offload 策略 |
| 换档 / A/B 成本 | 每次读 62 GB + 写 62 GB（约 5–7 分钟，见 Turbo 手册 §2.2） | 秒级换 adapter |
| 需要的能力 | bake 工具要会造 endpoint | loader 要放开 rank 256/316 靶集 + wrapper 内绑定 |

### 推荐：A 为主，B 只作验证

+ **B 用于正确性验证**：直接拿 LO 单文件，offload 关掉，跑几十帧的小 case，和
  官方 reference（`disable_hyperflow` passthrough = 逐位基座）对拍。这是最快确认
  "t/r 实现对不对"的手段。

+ **A 用于上线**：烘成 fl2va / ref2va 两份 partition，走现网同一套 deploy-config +
  GPUStack 流程。跟 Turbo 完全同构，运维不需要学新东西。

烘焙产物命名沿用现有约定：`MiniMax-H3-FL2VA-HyperFlow8-BF16-vLLM` /
`MiniMax-H3-Ref2VA-HyperFlow8-BF16-vLLM`。

⚠️ **基座红线**：只能烘进**官方未剪枝基座**（`MiniMax-H3/transformer`，
revision 已核一致）。**不能**融进现网 Pika / Singularity 的剪枝 partition——
S13P/S2P 那次已经证明跨底座融合会让片更差（偏暗、运动模糊、涂抹感），
速度也没收益。见 `docs/MiniMax-H3-PikaFlex与少步组合全量实测-2026-11-02.md` §结论 1。

---

## 7. 验收方案

### 7.1 三层验收，缺一不可

#### 第 1 层：数值对拍（离线，不需要出片）

用上游 reference 同 seed 跑 base 与 hyperflow 两条，取第一帧 latent 的 sha256 对比。
逐项检查：

+ `disable_hyperflow` 后**逐位等于基座**（这是检验我们的 t/r 管道没有污染基座路径的唯一硬指标）；
+ 8 步贪心路径的 video latent sha256 与 reference 一致（允许 bf16 归约顺序导致的
  1e-3 量级差异，用 relL2 判，不要用逐位）。

#### 第 2 层：同 seed 三方出片盲评

| 对照 | 步数 | 期望 |
|---|---|---|
| 官方基座 | 49 NFE（diffusers 默认） | 质量上限参照 |
| **hyperflow** | 8 NFE | 应接近基座 |
| 现网 Pika 6 步 | 6 NFE | 现网基线 |

AA 上的公开参照（Elo，2026-11 快照，会变动，仅作量级参考）：
Hyperflow H3 T2V **1155** / Editing **1156**，官方 MiniMax H3 T2V **1161** /
Editing **1126**，Pika H3 Flex T2V **1125**。
> 注意：AA 榜上是 **Hyperflow H3（LoRA 那条）**，不是 flash。flash 没有任何 Elo。

#### 第 3 层：工程指标

+ 4×A100-40G，1344×768，5.2 s 片：wall / denoise 分段耗时 vs 现网 Pika 78 s
  （denoise 62 s）。**预期是变慢**——我们自己实测过「8 步比 6 步慢 35–40%」
  （PikaFlex 手册 §3），所以别把"变慢"当 bug。

+ 峰值显存：现网 Pika 是 19.5–24 GiB/卡（合计 78–94 GiB）。hyperflow 的 DiT 是
  62 GB 未剪枝底座，**必须单独量**，别假设跟 Pika 一样。

+ 音频要单独 A/B：现有 e2e 精度用例只校验 aac/32000Hz/2ch 容器属性，音频内容
  一个字节都没比，测不出蒸馏带来的底噪或声像退化。

### 7.2 必须避开的测量陷阱（都是我们踩过的）

1. **单节点串行测的结论不可信**。节点自身漂移 ±3%，比要测的差异还大。必须双节点
   时间对齐 + 交换角色 + 只比尾部稳态（`bench/prod-baseline-20261114/HANDOVER.md` §3）。

2. **冷启动别混进稳态**。短测会把"慢热"当成"变慢"。
3. **不等步比较要拆开归因**。8 NFE vs 6 NFE 的"快/慢"和"好不好看"是两个结论，
   不要合一个。

---

## 8. 风险清单

| 风险 | 影响 | 处置 |
|---|---|---|
| **ADaLN cache 静默错配** | 出片"能看但不对"，不报错 | 启用 two-time 时强制关闭 adaln cache（§4.4） |
| `unique_timesteps` 与 endpoint 去重不一致 | 形状校验炸，或更糟静默错配 | 同一处算、复用同一个去重结果（§4.3） |
| endpoint 静默退化 | 单时间出片，质量掉但不崩 | 照抄上游的"无 endpoint 就抛错"（§4.1） |
| offload 与动态 LoRA 冲突 | 现网档起不来 | 主路径走离线烘（§6） |
| QKV 合并顺序错 | 出片结构崩坏（历史上有过） | 复用 `bake_turbo_lora.py` 的交错逻辑 + `--dry-run` 断言 |
| **`copy.deepcopy` 造 endpoint 直接 TypeError** | 照抄上游立刻挂 | 用 `_build_endpoint_embedder`（新建 +`load_state_dict`），见 §4.1 第 3 条 |
| 原生布局对未知名字只 warning+skip | endpoint 张量被丢、模块随机初始化，**照常出片但不对** | `load_weights` 对 `time_embedder.endpoint.*` 抛错；`post_load_weights` 校验是否真的载入（§12.2） |
| endpoint 名字不在 fp32 表 | fp32 悄悄掉 bf16 | 4 个名字已进 `MINIMAX_H3_FP32_PARAM_NAMES`（§12.2 第 3 条） |
| 满秩 embedder LoRA 被当低秩处理 | 系统性偏移，能加载只出垃圾 | 显式按 `新建端点 + scale·B@A` 构造（§5） |
| 融进剪枝底座 | 片更差且速度无收益 | 白纸黑字：只允许官方未剪枝基座（§6） |
| 西藏·韩·欧·美授权地域 | 合规 | LICENSE/NOTICE 随权重保留；UI 显示 "MiniMax H3"；生成内容标注 AI（§9） |

---

## 9. 许可证

LoRA 权重是 MiniMax-H3 的衍生作品，走 **MiniMax H3 社区许可**：

+ **地域**：授权不含欧盟 / 英国 / 韩国 / 美国；
+ **再分发**：须随附协议 + `NOTICE` 副本，标注修改过的文件，不得施加额外条款；
+ **商用**：年收入 > 2000 万美元需 MiniMax 书面授权；产品 UI 须显示 "MiniMax H3"；
+ **生成内容**：公开分发须明确标注 AI 生成；输出不得用于训练其他模型。

`MiniMax-H3-HyperFlow-LoRA/{LICENSE,NOTICE}` 已随权重落盘，别只搬 safetensors。

---

## 10. 不做的事（明确划出去）

+ ❌ **hyperflow-h3-flash**。它不是 LoRA，是换模型：`dropped_blocks=[6,21,22]`（fl2va）/
  `[9]`（ref2va）、102/114 层逐层低秩（rank 1–3137）、180 层 INT8 convrot、
  `time_embed_dim=16` 的 endpoint embedder、自定义 `_class_name`。
  已下载但未接（`MiniMax-H3-HyperFlow-Flash/` 里 fl2va_bf16 是**不完整**的中间产物，
  别拿它起服务）。

+ ❌ **"把低秩乘回稠密"绕过 flash**。乘回去约 29B、INT8 后约 29 GB，单卡 40G 就悬了。
+ ❌ **跨底座融合**（Pika / Singularity / DMAD 任何剪枝 partition）。
+ ❌ **改 `base_schedule` / shift / 步数**。8 NFE、12/3 都是权重标定的，
  `hyperflow_sigmas` 直接从 metadata 读，不要外推规律（Turbo 那边有过"同目录同任务
  只差一个小版本号、缩放差 16 倍"的先例）。

---

## 11. 相关文件

| 用途 | 路径 |
|---|---|
| 本权重（已落地） | `/nfs-models/wuhanjisuan894/models/MiniMax-H3-HyperFlow-LoRA/` |
| 官方未剪枝基座（diffusers 布局） | `/nfs-models/wuhanjisuan894/models/MiniMax-H3/{transformer,transformer_ref}/` |
| 基座共享组件 | `/nfs-models/wuhanjisuan894/models/MiniMax-H3/FL2VA/{text_encoder,video_vae,audio_vae,tokenizer,processor}` |
| 下载脚本 | `tools/minimax_h3/download_hyperflow_h3.sh`（含 sha256 清单 + 结构校验） |
| DiT（改这） | `vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py` |
| denoise loop（改这） | `vllm_omni/diffusion/models/minimax_h3/denoise_loop.py` |
| 现有 LoRA loader（参考写法，别照抄常量） | `vllm_omni/diffusion/models/minimax_h3/lora.py`、`npu/lora.py` |
| sigma 调度 | `vllm_omni/diffusion/sched/sigma_schedule.py` |
| 烘焙工具（复用 QKV 交错） | `tools/minimax_h3/bake_turbo_lora.py` |
| partition 组装 | `tools/minimax_h3_turbo/assemble_distilled_partition.py` |
| Turbo LoRA 手册（流程模板） | `docs/MiniMax-H3-Turbo-LoRA-接入手册.md` |
| 上游 reference | `github.com/Video-Rebirth/hyperflow` → `src/hyperflow_h3/{embedder,lora,blocks,schedule}.py` |
| 单测（已过） | `tests/diffusion/models/minimax_h3/test_minimax_h3_two_time*.py`（4 个文件） |
| 烘焙工具（已过 dry-run） | `tools/minimax_h3/bake_hyperflow_lora.py` |
| 烘焙工具单测（已过） | `tests/diffusion/models/minimax_h3/test_bake_hyperflow_lora.py` |

### 11.1 怎么在集群上跑这个单测

本地/管理节点跑不了（`devm` 是 x86_64，引擎镜像只有 arm64）。做法是挑一台 arm64
A100 节点，把改过的模块 bind-mount 覆盖进镜像再跑 pytest：

```bash
# gpu42 示例
ssh gpu42 'mkdir -p /tmp/twotime'
scp vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py \
    tests/diffusion/models/minimax_h3/test_minimax_h3_two_time.py gpu42:/tmp/twotime/
ssh gpu42 'IMG=crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-latest
PKG=/usr/local/lib/python3.12/dist-packages/vllm_omni
docker run --rm \
  -v /tmp/twotime/minimax_h3_transformer.py:$PKG/diffusion/models/minimax_h3/minimax_h3_transformer.py:ro \
  -v /tmp/twotime/test_minimax_h3_two_time.py:/tmp/twotime/test_minimax_h3_two_time.py:ro \
  -w /tmp/twotime --entrypoint python3 "$IMG" -m pytest /tmp/twotime/test_minimax_h3_two_time.py -q'
```

⚠️ 这样跑会刷一堆 `PytestUnknownMarkWarning` —— 因为 `/tmp/twotime` 下没有
`pyproject.toml`，markers 没注册。**这是测试环境的产物，不是代码问题**；
三个 marker（`core_model` / `diffusion` / `cpu`）在 `pyproject.toml` 的
`markers` 里都注册了，仓库内 `--strict-markers` 能过。要消掉就把 pyproject 一起
bind-mount 进去。

### 11.2 回归对照：怎么证明"改动没有引入回归"

镜像里的 `vllm_omni` 是 **`main` 之后**的构建（`sampling.py` 已经把
`create_h3_sample_solver` 换掉了），而工作树在 `feat/h3-semantic-bridge`，**比镜像旧**。
直接拿既有测试跑会有一批失败，但那些是**版本错位**，不是新代码的锅。

正确做法是**同一批测试跑两遍对照**：

```bash
# 1) 从 git HEAD 导出未改动的包作为基线
git archive HEAD vllm_omni/diffusion/models/minimax_h3 | tar x -C /tmp/h3base
tar czf /tmp/h3base.tgz -C /tmp/h3base vllm_omni/diffusion/models/minimax_h3
scp /tmp/h3base.tgz gpu42:/tmp/          # 改动后的包同理打到 /tmp/h3pkg

# 2) 同一组测试分别挂基线/改动包跑，抓 FAILED/ERROR 行
#    docker run -v <包路径>:$PKG/diffusion/models/minimax_h3:ro ... pytest <文件列表> \
#      | grep -E "^(FAILED|ERROR)" | sort > ids.txt
# 3) diff 两份 ids
```

2026-11-30 实测（`test_minimax_h3_production_sigmas` / `_turbo_matrix` /
`_strategy` / `test_adaln_cache` 四个文件）：

| | 结果 |
|---|---|
| 基线（git HEAD，未改动） | 31 failed, **87 passed**, 15 errors |
| 改动后 | 31 failed, **87 passed**, 15 errors |
| FAILED/ERROR 的 **测试 ID 集合** | 46 条，`diff` **完全相同** |

结论：那 46 条失败是版本错位造成的既有问题，**与本次改动无关**；
本次改动在这四个文件上零回归。

⚠️ 只看"通过数相同"不够——要 diff **失败 ID 集合**，否则两批不同的失败也能凑出
同一个数字。

---

## 12. 烘焙工具

`tools/minimax_h3/bake_hyperflow_lora.py`。必须在**仓库根目录**下跑（复用
`tools/minimax_h3/bake_turbo_lora.py` 的 `read_safetensors_header` /
`reorder_qkv_to_interleaved` / `swap_swiglu_halves`，绝对包路径导入）。

```bash
# 只读 header + base 的 index，几秒钟，不碰权重
python tools/minimax_h3/bake_hyperflow_lora.py   --base /nfs-models/wuhanjisuan894/models/MiniMax-H3/FL2VA/transformer   --lora  .../MiniMax-H3-HyperFlow-LoRA/minimax_h3_hyperflow_8step_v1.0.safetensors   --dry-run
```

2026-11-30 对**真实制品**的 dry-run 结果（fl2va 与 ref2va 两份底座都过）：

```text
modules=316  written tensors=212
rank=256 alpha=256.0 scale=1 gate=0.25 sigmas=9
new tensors (2): ['time_embedder.endpoint.proj_in.weight',
                  'time_embedder.endpoint.proj_out.weight']
dry-run OK against base (535 base tensors, 50 layers)
```

`212 = 200（50 块 × qkv/out/fc1/fc2）+ 8（2 refiner 块 × 同四项）+ 2 time_embedder

+ 2 endpoint`。

### 12.1 唯一必须做对的一件事

released 的 time_embedder 要接**两个不同的 delta**：

```text
time_embedder.proj_in.weight           <- released + delta(time_embedder)
time_embedder.endpoint.proj_in.weight  <- released + delta(endpoint_time_embedder)
```

两个都从 **released** 张量出发。如果先就地改了 `time_embedder.proj_in` 再由它派生
endpoint，就把 base 的 delta 折进了 endpoint 分支——**模型照样能跑，只是两个分支同时
错**。所以 `bake()` 在任何就地 patch 之前先给 released 张量做快照。

另外两个"能跑但错"的写法（单测已经把三种候选都算成互不相等再断言）：
把 endpoint delta 当成对已融合张量的又一次 patch；或者把 endpoint 当成 base 的别名。

`tests/diffusion/models/minimax_h3/test_bake_hyperflow_lora.py` 用一份等价缩小的
base + adapter 走**真实 `bake()` 代码路径**，逐个断言精确值（不是"变了就算过"）。

### 12.2 烘焙产物落地：引擎接线 ✅ 已完成

产物会多出 `time_embedder.endpoint.proj_in.weight` / `.proj_out.weight` 两个**新 key**。
让它们能被正确加载，做了四件事：

1. **在权重流之前装 wrapper。** `pipeline_minimax_h3.py` 在 `MiniMaxH3DiTModel(...)` 之后、
   任何张量流进来之前调 `enable_two_time(gate, copy_released=False)`，与
   `enable_vdn` / `enable_vsa_gates` 同一条契约（那里原来的注释就写着
   "The hybrid modules must exist before the branch tensors stream in"）。ref2va 形态
   对 `transformers_ref` 单独判断一次。

2. **`copy_released=False` 跳过快照拷贝**：烘焙路径的 endpoint 权重来自 checkpoint，
   模块只需要"先存在"。运行时 adapter 那条路仍然 `copy_released=True`。

3. **两个 endpoint 名字进 `MINIMAX_H3_FP32_PARAM_NAMES`**。这张表是按**全名**匹配的，
   漏了就是 fp32 悄悄掉到 bf16。

4. **两处"静默失败"改成报错**（这是本节的重点，见下）。

#### 两个会静默出错的方向

原生（partition）布局的 `load_weights` 对待未知名字**只是 warning + skip**：

```text
logger.warning("Skipping MiniMax H3 weight not present in model: %s", name)
```

于是"忘了接线"的后果是：endpoint 张量被跳过、模块保持随机初始化，模型**照常出片**，
只是不对。所以加了两道闸：

| 情况 | 现在的行为 |
|---|---|
| checkpoint 带 `time_embedder.endpoint.*` 但模型没有该模块 | `load_weights` **抛错**，提示 partition 必须声明 `_minimax_h3.two_time` |
| 声明了 `two_time` 但 `load_weights` 没汇报这两个张量 | `post_load_weights` **抛错**，提示烘焙产物必须带这两个张量、运行时 adapter 必须用 `copy_released=True` |

第二道闸只在 `_two_time_endpoint_from_checkpoint`（即烘焙路径）下生效——运行时 adapter
是先加载后 wrap，`_loaded_param_names` 里当然没有 endpoint，不该误报。

### 12.3 两条交付路径的分工（对应 §6）

| | 何时装 wrapper | endpoint 权重从哪来 |
|---|---|---|
| **运行时（验证用）** | 加载**之后** | `_build_endpoint_embedder` 从 base 拷贝 |
| **烘焙 partition（生产）** | 加载**之前** | checkpoint 里的 `time_embedder.endpoint.*` |

两条路径共用同一个 `MiniMaxH3TwoTimeEmbedder`，差别只在"何时"和"从哪来"。

### 12.4 第一次真机烘焙（fl2va，2026-11-30）

```text
产物  /nfs-models/wuhanjisuan894/models/MiniMax-H3-FL2VA-HyperFlow8-BF16/transformer
体积  62 GB    tensor 数 537（535 底座 + 2 endpoint）    total_size 已更新
patched 212 tensors
||delta|| / ||W|| : min=0.0001 median=0.0002 max=0.0049
```

delta 量级与 Turbo 那批（median 0.0001–0.0015）同档，**没有出现"融合缩放取错"那种
量级异常**。

**endpoint 恒等式在真实张量上逐个验过**（从底座读 released、从 LoRA 重算 delta、
与烘焙产物比对，scale = 1.0）：

| 张量 | dtype | `max\|got−(released+own_delta)\|` | 折进另一分支的差 | 不加 delta 的差 |
|---|---|---|---|---|
| `time_embedder.proj_in.weight` | fp32 | **0.000e+00** | 1.584e-03 | 1.239e-03 |
| `time_embedder.endpoint.proj_in.weight` | fp32 | **0.000e+00** | 1.239e-03 | 1.584e-03 |
| `time_embedder.proj_out.weight` | fp32 | **0.000e+00** | 3.271e-04 | 3.137e-04 |
| `time_embedder.endpoint.proj_out.weight` | fp32 | **0.000e+00** | 3.137e-04 | 3.271e-04 |

+ 四个张量**逐个精确相等**（不是"接近"）；
+ 两个"能跑但错"的候选都被数值排除（差值非零）；
+ base 与 endpoint 两支互不相同；
+ 四个张量都是 fp32。

**也就是说：烘焙那一半是对的。** 阻塞上线的是加载侧的名字问题（§4.5）。

### 12.5 测试确定性：别在未初始化的 vLLM 参数上做算术

vLLM 的 tensor-parallel 线性层参数是 `torch.empty` 出来的**未初始化**内存。
集成测试里如果写 `param.add_(0.5)` 再比较，结果会是 NaN 或垃圾，**取决于分配器状态** ——
同一份代码会时红时绿（我们就遇到过：同一套测试先 56 passed，第二天 2 failed，
报 `nan`）。必须显式 `param.copy_(确定性 ramp)` 覆盖。

改完之后连跑三次都是 56 passed。

### 12.6 组装可服务 partition（2026-11-30 已完成两份）

烘焙产物只有 `transformer/`，**还不能起服务** —— 必须先组装出带 `model_index.json`
的 partition。用既有的**唯一受认可**通道 `assemble_distilled_partition.py`（它顺带写
provenance），不要手搓：

```bash
python -m tools.minimax_h3_turbo.assemble_distilled_partition \
  --base-partition  <MiniMax-H3/FL2VA 或 Ref2VA> \
  --fused-transformer <烘焙产物>/transformer \
  --output <产物>-vLLM \
  --num-inference-steps 8 \
  --base-schedule "1,0.931506,0.839236,0.703462,0.5,0.296538,0.160764,0.068494,0" \
  --video-shift 12 --audio-shift 3 \
  --two-time-gate 0.25 \
  --external-fusion-audit tools/minimax_h3/bake_hyperflow_lora.py \
  --source-lora minimax_h3_hyperflow_8step_v1.0.safetensors \
  --lora-checkpoint <LoRA 绝对路径>
```

三个为 HyperFlow 新加的参数，都是必要的：

| 参数 | 为什么必须 |
|---|---|
| `--base-schedule` | 工具默认生成**均匀**网格，而 HyperFlow 是非均匀的 9 点表。不传就等于用错采样表 |
| `--two-time-gate` | 写出 `_minimax_h3.two_time.gate`；引擎靠它决定装 wrapper。同时把 `supports_num_inference_steps_override` 置 false |
| `--external-fusion-audit` | `verify_lora_fusion` 只认 LightX2V Turbo 的靶集（HyperFlow 多了 endpoint，它会直接报 "unrecognised LoRA tensor"）。传这个参数会**如实记录** `fusion_verification.method = "external"` 并写明是谁审的，而不是伪造一个没跑过的校验块 |

产物（两份都已在 `/nfs-models/wuhanjisuan894/models/`）：

```text
MiniMax-H3-FL2VA-HyperFlow8-BF16-vLLM/   partition=fl2va  tasks=[t2va, fl2va]
MiniMax-H3-Ref2VA-HyperFlow8-BF16-vLLM/  partition=ref2va tasks=[ref2va]
```

`model_index.json` 的 `_minimax_h3` 实际内容（fl2va）：

```json
{"partition": "fl2va", "tasks": ["t2va", "fl2va"],
 "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
 "base_schedule": [1, .931506, .839236, .703462, .5, .296538, .160764, .068494, 0],
 "distilled": {"num_inference_steps": 8, "supports_num_inference_steps_override": false,
               "lora_rank": 256, "lora_alpha": 256, "effective_lora_scale": 1.0,
               "fusion_verification": {"method": "external",
                                       "verified_by": "tools/minimax_h3/bake_hyperflow_lora.py"}},
 "two_time": {"gate": 0.25}}
```

**引擎侧已实测能读懂它**：`_read_base_schedule` → 8 步 / 9 个位置点，
`_read_two_time_gate` → 0.25，shift 12/3。

### 12.7 起服务时的两条契约

1. **步数被钉在 8**。`base_schedule` 存在时 `_resolve_sigma_positions` 会拒绝其他
   步数（400）。请求要么省略 `num_inference_steps`，要么显式传 8。

2. **AdaLN cache 必须关**。它按 timestep 预算 `adaln_proj`，two-time 下同一个 t 在不同
   r 下投影不同 —— 命中后**形状对、数值错**。已经在 pipeline 构造期自动关闭
   （`_disable_adaln_cache_for_two_time`，任一分区声明 two_time 即触发并打日志），
   不用操作者手动设。DiT 侧仍保留 forward 期守卫做兜底。

### 12.8 起服务暴露的第二个 bug：endpoint 分支的 bias 没被写出来

第一次真起服务时，权重加载**成功**（`Loading weights took 129.03 seconds`，13/13 分片），
随后 worker 被拒：

```text
ValueError: The quantization config is None, and the following weights were not
initialized from checkpoint:
{'transformer.time_embedder.endpoint.proj_out.bias',
 'transformer.time_embedder.endpoint.proj_in.bias'}
```

**根因**：LoRA 只带 weight 的增量，而 endpoint 模块还有一个 `bias` 参数（构造函数
`bias=True` 建出来的）。烘焙工具只写了 `time_embedder.endpoint.*.weight`，
两个 bias 从未落盘 → 加载后仍是未初始化内存。

**为什么之前的测试没抓到**：那份 tiny-arch 端到端测试是拿
`model.named_parameters()` 逐个喂的，bias 自然在里面；真实 checkpoint 里根本没有这两个
key。**只有真起服务才会暴露。**

**修法**：烘焙时对每个"新分支"的 weight 目标，同时把 released 的同名 bias 拷过去
（endpoint = released + weight 增量，bias 不加增量——LoRA 不含 bias）：

```text
time_embedder.endpoint.proj_in.weight  <- released.weight + delta
time_embedder.endpoint.proj_in.bias    <- released.bias          （原样）
```

配套注意：**新 key 的 shard 归属必须在写入时记下来**。事后用
`key.replace(".bias", ".weight")` 反查 base 的 `weight_map` 会 KeyError ——
那是新 key，base 里没有对应条目（这个坑我当场踩了一次）。

`test_bake_hyperflow_lora.py::test_new_branch_inherits_the_released_biases` 现在会把
bias 缺失、bias 值不对、index 里缺 bias 条目这三件事一起钉住。

---

## 13. 首次真机出片（2026-11-30，gpu33）

**第一次端到端跑通**：HyperFlow 8 步 partition 在 4×A100-40G 上起服务并出片。

| 项 | 结果 |
|---|---|
| 服务启动 | `Application startup complete`，日志确认 `two-time conditioning: gate=0.25` + `AdaLN cache disabled` |
| 请求 | t2va，`num_inference_steps: 8`（被 base_schedule 接受，未 400） |
| 输出（大） | **h264 1344×768 / 24fps / 124 帧 / 5.175 s + aac 32kHz 立体声**，3.2 MB |
| 输出（小） | h264 832×480 / 2.33 s + aac 32kHz 立体声 |
| 峰值显存 | ~19.7 GiB/卡（40 GiB 卡，余量充足） |
| 墙钟（1344×768 5 s，8 步） | **约 100 s** |
| 产物 | `/nfs-output/hf-smoke/fox_1344x768_5s.mp4`、`fox_480p_2s.mp4`、`frame{60,110}.png` |

抽帧人工复看（第 60 帧 / 第 110 帧）：画面是提示词描述的雪林红狐，低角度跟拍；
第 110 帧已转为狐狸奔离、镜头停在带脚印的雪地 —— **与提示词的分镜顺序一致**，
无噪点、无色彩崩坏、无解剖结构错乱。

**速度与预期一致**：8 步约 100 s，现网 Pika 6 步约 78 s，比值 ≈1.28，
与手册 §7 里"我们实测 8 步比 6 步慢 35–40%"的预期同向（略优）。

### 13.1 一个必须记住的运维教训：机器"空闲"要把主机内存算进去

同一份代码、同一个请求，在 **gpu42 上 CUDA OOM**（`ncclUnhandledCudaError: out of memory`），
在 **gpu33 上顺利跑完**。差别不在 GPU：

| 节点 | GPU 空闲 | 可用主机内存 | 结果 |
|---|---|---|---|
| gpu42（当时已被我自己的 bake/容器占过） | 4×0 MiB | **116 G** | ❌ CUDA OOM |
| gpu33 | 4×0 MiB | **238 G** | ✅ 完成，峰值 19.7 GiB/卡 |

`enable_cpu_offload: true` 把 62 GB DiT + 63 GB 文本编码器放在**主机内存**里。
主机内存被压低时，offload 失效，权重回落到 GPU → OOM。**"GPU 空闲"不等于"这台机能用"**，
必须同时看 `free -g` 的 available（这次是真踩到了，见手册 §5.4 那条页缓存教训的同类问题）。

### 13.2 起服务时踩到的另一个坑：`docker rm` 与 `docker run` 的竞态

重启脚本里 `docker rm -f $NAME` 紧接着 `docker run`，而 `docker run` 的输出被
`>/dev/null 2>&1` 吞掉 —— 端口还没释放，`docker run` 失败，**脚本却"成功"返回**，
接下来 10 分钟的就绪轮询全部空转。现象是 GPU 一直是 0 MiB。

修法：`rm -f` 后 `sleep 2~3`，并且**不要吞掉 `docker run` 的输出**；轮询时同时检查
`docker ps` 里容器是否还活着（这次就是靠 `docker ps -a` 看到 `Exited (137)` 才定位到)。

---

## 14. 官方 harness 与我们配方的差异（2026-11-30 核实）

### 14.1 官方确实有示例和 harness

`github.com/Video-Rebirth/hyperflow` → `src/hyperflow_h3/examples/`：
`generate_fl2va.py`、`generate_ref2va.py`、`common.py`。装好后有两条 CLI：

```bash
pip install "hyperflow-h3[examples] @ git+https://github.com/Video-Rebirth/hyperflow"
hyperflow-h3-fl2va  --prompt "..." --image first.png --gpus 4
hyperflow-h3-ref2va --prompt "..." --ref subject.png --ref clip.mp4
```

对**判断质量差距**有用的参数：

| 参数 | 作用 |
|---|---|
| `--baseline` | 跑**无 LoRA 的官方 diffusers 管线**（`--num-inference-steps` 默认 50 → 49 NFE），同 seed 做 A/B。**这才是判断"8 步是否接近基座"的官方手段** |
| `--sol-attn` + `--dense-steps/--dense-layers/--sol-tau` | NVIDIA Sol-Attn 稀疏注意力（SM80+，多卡可用）；手册 §7 说的唯一可信加速杆 |
| `--attention-backend sdpa\|fa3` | 稠密注意力后端 |
| `--gpus N` | DiT 走 **Ulysses 序列并行**（默认 min(4, 可见卡)）；`--gpus 1` 是官方单卡 + CPU offload 配方 |

### 14.2 ⚠️ 官方配方在 4×A100-40G 上跑不起来

2026-11-30 在本集群实测：镜像里 `pip install` 成功、`hyperflow-h3-fl2va` 起得来，但 4 卡拉 Ulysses 直接 OOM：

```text
File "diffusers/modular_pipelines/minimax_h3/encoders.py", line 90, in get_qwen3vl_prompt_embeds
    hook.pre_forward(text_encoder)
File "diffusers/modular_pipelines/components_manager.py", line 119, in pre_forward
    module.to(self.execution_device)
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 250.00 MiB.
GPU 0 ... 39.49 GiB total, 38.47 GiB in use
```

根因是官方的**两段式切分**：rank 0 独自跑 **62 GB 文本编码器**，再广播给其它 rank。
40 GB 卡装不下 62 GB 编码器。官方那张性能表是 H200（141 GB）标定的。

**结论：官方配方在我们硬件上不可运行**；vllm-omni 的 TP4（编码器与 DiT 都切 4 份 + CPU offload）
是让 HyperFlow 在本集群跑起来的**必要条件**，不是可选优化。

### 14.3 因此"官方质量数字"不能直接套到我们身上

官方是 **Ulysses SP4 + sdpa/FA3**，我们是 **TP4 + FLASH_ATTN**。模型卡自己写着：

> 在不同 GPU 数量或注意力后端之间，生成的视频仅在视觉上相似（PSNR ≈ 27 dB / ≈ 34 dB）：
> 分片策略和算子实现会改变 bf16 归约的顺序。

所以引擎内产物与官方宣称质量**不必然等价**。要拿官方口径，必须在能跑官方配方的机器上跑
`--baseline`；要拿我们口径的结论，只能盲评。

### 14.4 已确认：我们的 two-time 分支不是摆设

`gate=0.0` 会让区间项精确消失（`out = t_emb + 0·(r_emb − t_emb)`），是天然的消融开关，
不需要改代码。同一 case、同 seed、同画布：

| 对比 | PSNR（average） |
|---|---|
| gate=0.25（two-time 生效）vs gate=0.0（等价单时间） | **18.42 dB** |
| HyperFlow-8step vs Pika-6step（同 case 同 seed） | **13.20 / 16.12 / 13.87 / 14.55 / 16.56 dB** |

两组都是"完全不同的片子"级别，不是近似重复。也就是说：

+ 我们的双时间条件**确实在起作用**（排除了"白接"）；
+ 但 HyperFlow 与 Pika 的**差异并不小**，差别在于**质量档位接近**，而不是输出接近。

质量档位接近符合 AA 公开数据（1155 vs 1125，差 30 分）。**单条片子目视分不出，属于预期**；
要下结论必须做盲评成对比较。

产物：`/nfs-output/hyperflow-eval-20261130/compare/*_hf8_left_pika6_right.png`（5 组并排单帧），
`conditions/` 里 5 条 `pika6step` 对照片与 hyperflow8step 同名并排。

### 13.3 耗时对比（时间对齐，双节点同时跑，2026-11-30）

方法按 §7.2 的规矩来：**两台节点同时起服务、同时发同一批 case、丢弃第一条（含编译冷启动）、
只比第 2 轮热态**。轮询 2 s 抓 phase 切换，拿到 prepare / denoise / decode 分段。
每个变体各跑 2 轮 × 5 个 case。

| case（5 s，1344×736） | HyperFlow 8 步 | Pika 6 步 | 比值 |
|---|---|---|---|
| g1_T2VA 夜市人群 | 100.2 s | 80.1 s | 1.25 |
| s10 VFX | 100.6 s | 80.1 s | 1.26 |
| s11 微表情 | 90.1 s | 80.1 s | 1.13 |
| showcase balcony-orbit | 100.1 s | 80.1 s | 1.25 |
| showcase farm-tracking | 100.5 s | 80.1 s | 1.25 |
| **中位** | **100.2 s** | **80.1 s** | **1.251（+25.1%）** |

分段（中位）：

| | HyperFlow 8 步 | Pika 6 步 | 比值 |
|---|---|---|---|
| denoise | **80.2 s** | **60.1 s** | **1.334（+33.4%）** |
| **单步去噪** | **10.03 s** | **10.02 s** | **1.001** |
| NFE 比 | 8 / 6 = 1.333 | | |

#### 两条结论

1. **denoise 的比值 1.334 与 NFE 比 8/6 = 1.333 吻合到小数点后三位，
   单步去噪耗时 10.03 s vs 10.02 s（差 0.1%）。**
   也就是说：**两个 partition 的单步成本完全一样，全部延迟差来自 6→8 步**，
   我们的双时间条件注入**没有可观测的每步开销**（endpoint 分支只有约 15M 参数）。

2. **墙钟只涨 25.1%，小于 denoise 的 33.4%**，因为 prepare/decode/save 这些固定开销被摊薄。

冷启动量级（第 1 轮）：g1 HyperFlow 201.7 s vs 热态 100.2 s；g1 Pika 220.5 s vs 80.1 s。
**首条请求的时间不能用来比速度** —— 这与 §7.2 和交接文档里的教训一致。

> 与现网基线的一致性：`bench/prod-baseline-20261114/SUMMARY.md` 里 Pika 6 步中位 **78 s**
> （denoise 62 s），本次热态 **80.1 s**（denoise 60.1 s），同量级、同分段结构。

**推论**：想比 Pika 快，只有两条路 —— 降 NFE（`base_schedule` 钉死 8，做不到）
或降单步成本（**SLA 稀疏注意力**是唯一可信杠杆，见 §7）。

---

## 15. 补测用例（2026-11-30 晚）

原 gate 套件的两个缺口：**ref2va 覆盖太少**（只有 2 条，且 g6/g11 因用例自身缺参考素材直接失败），
以及**只跑了 seed 42**（用例文件里写了 `seeds: [42, 43]`）。

### 15.1 新增 ref2va 用例集

`docs/h3-gate-cases-ref2va/`（8 条，与原套件分开，不改动原文件）。参考素材全部用
`h3_gate/assets` 里现成的：

| case | 参考输入 | 覆盖点 | denoise |
|---|---|---|---|
| `r1_ref2va_single_image_identity` | 1 图 | 单人身份保持 | 140.2 s¹ |
| `r2_ref2va_two_images_composite` | 2 图 | 主体 + 场景合成 | 90.1 s |
| `r3_ref2va_four_images` | 4 图 | 多参考共存、各自深度层 | 100.1 s |
| `r4_ref2va_video_motion_transfer` | 1 视频 | 动作/运镜迁移 | **220.2 s** |
| `r5_ref2va_image_plus_video` | 1 图 + 1 视频 | 身份 + 运镜组合 | **220.2 s** |
| `r6_ref2va_image_plus_audio` | 1 图 + 1 音频 | 音色复用 | 80.1 s |
| `r7_ref2va_mixed_image_video_audio` | 图+视频+音频 | 三路条件同时 | **191.2 s** |
| `r8_ref2va_15s_video_continue` | 1 视频 | 15 s 续写 | **500.4 s** |

¹ r1 是服务起来后的第一条请求，含编译预热门控，不代表该形状的真实成本。

**8/8 出片，ffprobe 全绿**（5 s → 124 帧 / 5.175 s；15 s → 362 帧 / 15.08 s；均带 32 kHz 立体声）。

### 15.2 ref2va 的成本结构（新发现）

同是 8 步、同画布，**denoise 时间随参考媒体类型显著变化**：

```text
图 1 张          ~80–90 s   （与 t2va 同级）
图 4 张          100.1 s
视频 1 段        220.2 s    ≈ 2.75×
图 + 视频        220.2 s
图 + 视频 + 音频  191.2 s
15 s + 视频      500.4 s
```

原因：参考视频会被抽帧成参考行拼进 packed sequence，序列变长直接抬高注意力成本。
**视频参考是 ref2va 的成本主项，不是图片数量**。压测/容量规划要按"有没有视频参考"分档，
不能按"参考数量"估。

### 15.3 seed 43 稳定性补测

`g1 / s10 / s11 / showcase_balcony-orbit / showcase_farm-tracking` 在 seed 43 全部重跑：

| case | seed 42 | seed 43 |
|---|---|---|
| g1 夜市人群 | 100.2 s | 100.2 s |
| s10 VFX | 100.6 s | 100.2 s |
| s11 微表情 | 90.1 s | 90.1 s |
| balcony-orbit | 100.1 s | 100.1 s |
| farm-tracking | 100.5 s | 100.1 s |

**耗时与 seed 无关**（差 ≤0.5 s），符合预期：种子只改噪声，不改计算量。
片子内容不同（可用于盲评的稳定性对照）。

### 15.4 当前总覆盖

```text
t2va   hyperflow8step(seed42)   26
t2va   hf8step_s43               5
fl2va  hyperflow8step            9
ref2va hyperflow8step           10
t2va   pika6step（对照基线）       5
                                 ──
                          合计    55 条，ffprobe 55/55 有效
```

目录：`/nfs-output/hyperflow-eval-20261130/`（`conditions/` 62 条软链，按条件命名；
`compare/` 5 组并排单帧；`videos/ meta/ index.json README.md`）。

---

## 16. edit 行的 endpoint 语义（2026-11-30 实现）

### 16.1 之前为什么是拒绝

`fill_endpoints()` 原本对"自带 timestep 的行"（latent edit / timeline guide）直接抛错：
这些行的 `t` 与批次不同，而官方参考实现 `build_row_time_pairs` **只定义了三种行**
（生成行 / 钉住行 / 音频参考行），没有第四种。猜一个 `r` 等于静默出错，所以选择报错。

代价是：**官方 AA Editing v1.1 排 #2 的那条能力，在我们的 HyperFlow 分区上是关着的。**

### 16.2 语义怎么定：把 edit 的 mask 原理用到 endpoint 上

edit 行是由这条公式造出来的（`latent_mask.py::MiniMaxH3LatentEdit.target_timesteps`）：

```python
t_row = clamp(1.0 - mask_rows * sigma, max=condition_timestep)
```

即：**该行的有效噪声水平就是 `mask * sigma`**（`mask=1` 等于完全重绘、`mask=0` 等于完全保留）。
既然如此，该行的区间终点就该是**同一个 mask 作用在下一个 sigma 上**：

```python
r_row = min(1.0 - (1.0 - t_row) * sigma_next / sigma, condition_timestep)
```

—— 就是 edit 那条公式把 `sigma` 换成 `sigma_next`，**连 `max=cond` 的 clamp 都一模一样**。

这个写法让三种边界情况**精确成立、不需要任何特殊判断或 epsilon**：

| 情况 | 为什么自然成立 |
|---|---|
| `mask == 1`（完全重绘） | `t_row = 1-sigma` → `r_row = 1-sigma_next = r_video`，与普通生成行**完全一致** |
| 被 clamp 在 `cond` 的行（`mask == 0`，完全保留） | `r_row = min(1-(1-cond)·k, cond) = cond = t_row` —— 区间**精确塌成一点**，与锚点行同语义 |
| `0 < mask < 1` | `r_row` 落在 `r_video` 与 clean 之间，比例与该行起始的干净程度一致 |

### 16.3 实现与验证

| 位置 | 改动 |
|---|---|
| `denoise_loop.py::fill_endpoints` | 不再抛错；新增 `sigma_ratio` / `video_cond_timestep` / `audio_cond_timestep`，按上式逐行算 |
| `denoise_loop.py::forward_kwargs` | 透传上述三个参数 |
| `denoise_loop.py::minimax_h3_denoise_loop` | 每步传 `sigma_ratio = sigma_next / sigma` 与两个 cond timestep |
| 缺参数时 | 仍然抛错（"edit rows need sigma_ratio and both conditioning timesteps"）——宁可报错也不猜 |

单测（`test_minimax_h3_two_time_endpoints.py`，4 条新增）：

```text
mask=1        -> r_row == r_video            ✓
clamp 到 cond -> r_row == t_row == cond      ✓（精确相等）
mask=0.5      -> r_row == 1 - 0.5*sigma_next ✓ 且严格落在 r_video 与 cond 之间
音频 edit 行  -> 用自己的 audio cond timestep 塌缩 ✓
缺 sigma_ratio -> 抛错                        ✓
```

全套：**CPU 64 passed，GPU 端到端 5 passed，既有 5 个 H3 测试文件零回归（57 条失败 ID 逐条相同）**。

### 16.4 ⚠️ 尚未做端到端生成验证

latent edit **不在 JSON 任务接口上**：它走的是 multipart 的
`source_video` / `source_audio` + `video_noise_mask` / `audio_noise_mask`
（`entrypoints/openai/video/generation/helpers.py` → `LatentEditInput`）。
本轮只做到"语义定义 + 实现 + 单测 + 回归"，**没有真的发一条 edit 请求看片**。

下一轮要做的：构造一个 multipart edit 请求（给一段源视频 + 一张 mask），在 HyperFlow 分区上
跑通并人工复看。在那之前，"editing 能力已解锁"只能说**代码路径通了**，不能说**出片验证过**。

### 16.5 端到端验证（2026-12-01，已跑通）

§16.4 的缺口补上了：用 multipart `POST /v1/videos` 发真实 latent-edit 请求，
源视频取我们之前生成的 `fox_1344x768_5s.mp4`，同 prompt / 同 seed / 8 步，
只改 `video_noise_mask`：

| mask | 左半 PSNR | 右半 PSNR | 整帧 |
|---|---|---|---|
| **标量 0**（全保留） | 38.94 dB | 39.23 dB | 39.08 dB |
| **标量 1**（全重绘） | 14.52 dB | 15.40 dB | 14.94 dB |
| **左半=1 / 右半=0** | **25.32 dB** | **39.18 dB** | 28.15 dB |

读法：

+ 全保留 → 与源几乎一致（**39 dB**），说明 edit 管线把源当锚点、双时间分支没有破坏它；
+ 全重绘 → 与源完全不同（**15 dB**），说明掩码=1 时确实按普通生成走；
+ **左半掩码 → 左半掉到 25.3 dB（被重绘），右半 39.18 dB（几乎等于全保留基线 39.23 dB，差 0.05 dB）**。

也就是说：**掩码区域被重绘、非掩码区域被保持**，空间语义成立。人工看帧也没有接缝
（掩码在 2×2 token 上 max-pool、在 latent 网格上 area 缩放，边界天然是软的）。

**这就是 §16.4 缺的最后一块证据。** 现在可以说：官方 AA Editing v1.1 排名 #2 所依赖的
那条能力，在我们的 HyperFlow 双时间分区上**代码路径通、且出片验证过**。

产物：`/nfs-output/hf-edit/{edit_mask0,edit_mask1,edit_maskleft}.mp4` +
`frame_maskleft.png` / `frame_source.png`。

### 16.6 编辑的耗时账：**不便宜，成本等于重新生成**（2026-12-01）

问题：latent edit 是否比整段重新生成便宜？掩码区域越小是不是越省？

方法：同 prompt / 同 seed / 同画布（1344×768、5 s、8 步）、同源视频，只改 `video_noise_mask`；
跑 2 轮取第 2 轮（第 1 轮含编译预热）。计时取引擎自报的 `stage_durations`，不是墙钟。

| 变体 | 整请求 | **diffuse（去噪）** | `_encode_local_media`（源解码） |
|---|---|---|---|
| 纯 t2va（无源、无掩码） | 92.97 s | **79.56 s** | 0.004 s |
| edit，掩码全 0（**100 % 保留**） | 106.48 s | **78.83 s** | 10.92 s |
| edit，掩码 25 % 面积 | 106.86 s | **78.78 s** | 11.08 s |
| edit，掩码 50 % 面积 | 108.22 s | **79.82 s** | 10.97 s |
| edit，掩码全 1（**100 % 重绘**） | 92.96 s | **79.07 s** | 0.0035 s |

#### 三条结论

1. **去噪时间与掩码完全无关**：78.78–79.82 s，跨 4 种掩码面积 + 对照组总跨度 **1.04 s（1.3 %）**，
   和纯 t2va 的 79.56 s 同值。
   原因：成本由 **packed sequence 长度**决定，而长度只跟画布/帧数有关；掩码=0 的行

   照样过全部 50 个 block，只是它的 timestep 被钉住。所以"少改一点就更便宜"在本架构上不成立。

1. **编辑比重新生成贵约 13.5 s**，且这 13.5 s 全部来自 `_encode_local_media`（解码源视频 ≈ 11 s），
   与掩码面积无关（25 % 和 50 % 面积都是 11 s）。

1. **掩码全 1 会被消除**：`_encode_local_media` 掉到 0.0035 s —— 引擎检测到"没有任何要保留的行"，
   直接跳过源解码，整请求塌回纯 t2va（92.96 s vs 92.97 s）。这是既有的 all-generate elision。

**所以编辑的价值是"控制"，不是"省钱"**：它唯一的不可替代性是非掩码区域逐像素保持

（§16.5 实测右半 39.18 dB vs 全保留基线 39.23 dB），而重新生成做不到这一点。
按成本定价的叙事不成立；按"避免重拍/保持背景一致"的价值定价才成立。

### 16.7 一个测量脚本的坑

第一轮 `edit_mask_small` 两次都记为 `timeout`，实际是 **JSON 掩码文件根本没 scp 到节点**，
`curl -F "@不存在的文件"` 失败 → stdout 为空 → 我的脚本从空响应里取 `id` 得到空串 →
接着去轮询 `/v1/videos//`。**表现为"超时"，真相是"提交失败"**。

修法两条，都已落地：提交后**校验 `id` 非空并立刻报错**；`curl` 加 `-sS` 让错误不被吞掉。
另有旁证：`GET /v1/videos?limit=20` 只列出 8 条，与"应有 10 次请求"对不上 —— 一眼就能看出提交没成功。

### 16.8 勘误：latent edit **不是** HyperFlow 相对 Pika 的优势（2026-12-01）

我在口头汇报里说过「Pika 那边没有 latent-mask 编辑这条链路」——**这句话是错的**，在这里更正。

**证据一：同一个 pipeline 类。** `supports_latent_mask_editing` 是按 `_class_name` 查的
（`diffusion/model_metadata.py`），两个 partition 的 `model_index.json` 都是：

```text
Pika-H3-Flex-FL2VA-BF16-vLLM          _class_name = MiniMaxH3Pipeline
MiniMax-H3-FL2VA-HyperFlow8-BF16-vLLM _class_name = MiniMaxH3Pipeline
```

**证据二：直接跑给 Pika 看。** 同源视频、同 prompt/seed/画布，在 Pika 分区上发同样的两条 edit 请求：

| 变体 | 左半 PSNR | 右半 PSNR |
|---|---|---|
| Pika，掩码全 0 | 38.94 dB | 39.23 dB |
| **Pika，左半掩码** | **21.29 dB** | **39.15 dB** |
| HyperFlow，左半掩码 | 25.32 dB | 39.18 dB |

Pika **跑得通**，而且非掩码区域的保持程度与 HyperFlow **等价**（39.15 vs 39.18 dB，差 0.03 dB）。

**所以这次改动到底做了什么**：它是**修复回归**，不是新增能力。
在我改 `fill_endpoints` 之前，HyperFlow 的双时间条件会让 edit 请求**直接抛错**
（"cannot infer an endpoint for rows that carry their own timestep"）；
Pika 因为 `two_time` 为空、走的是单时间路径，**本来就能跑**。
我的改动是把 HyperFlow 恢复到与 Pika 相同的功能水位。

**一个副产品观察**：掩码全 0 时两个 partition 的 PSNR 完全相同（38.938326 / 39.225022 逐位一致），
说明"全保留"这条路**根本没有跑模型**，只是源视频过了一遍 VAE 编解码。这也解释了 §16.6 里
掩码全 0 的去噪时间却仍与全量生成相同 —— 去噪照样跑了，但输出被 restore 掩码覆盖回源。
（严格说：`diffuse` 阶段确实算了 8 步，只是结果被丢弃。这是一处可以优化掉的白算。）

**结论**：HyperFlow 相对 Pika 的优势只有质量（AA Elo T2V 1155 vs 1125），**没有功能差异**。
latent edit、ref2va、fl2va、15 s 长镜这些能力，Pika 全都有。

---

## 17. 注意力后端 A/B：FLASH_ATTN vs TORCH_SDPA（2026-12-01）

§14.3 留了一个未验证变量：官方用 **sdpa**，我们用 **FLASH_ATTN**，而模型卡说换后端会让 PSNR 掉到
27 dB 级别。本节把这个变量单独测掉。

### 17.1 为什么不能简单换 env

`data.py::_resolve_attention_config` 的优先级是：**部署档里已写 `default` 时，环境变量直接被忽略**。

```python
if normalized.default is not None:
    return normalized          # <- env var 走不到这里之后
env_attention_backend = os.environ.get("DIFFUSION_ATTENTION_BACKEND")
```

所以 `-e DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA` **不生效**（这也是之前那些
`-e DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN` 一直是无害冗余的原因）。必须改部署档：
`/nfs-output/deploy-configs/minimax_h3_fl2va_sdpa.yaml`，只把第 25 行改成 `TORCH_SDPA`，
**并行度一字未动**（TP4 / SP1 / Ulysses 1）。

启动日志确认生效：

```text
attention backend 'SDPA' for role='self' via attention_config
attention backend 'SDPA' for role='minimax_h3.token_refiner'
```

（4 个 rank 各一份）

### 17.2 结果

同 5 条 detail-stress 用例、同 prompt/seed/画布（1344×736、5 s、8 步）：

| 用例 | HF-FA | HF-SDPA | Pika(现网) | FA/Pika | SDPA/Pika |
|---|---|---|---|---|---|
| s2 面部纹理 | 54.6 | 35.0 | 68.1 | 0.80 | 0.51 |
| s5 逆光细电线 | 584.2 | 603.1 | 904.8 | 0.65 | 0.67 |
| s6 HDR 运动模糊 | 16.7 | 23.7 | 50.0 | 0.33 | 0.47 |
| s7 远景人脸 | 164.4 | 155.0 | 209.0 | 0.79 | 0.74 |
| s8 自然材质 | 54.5 | 50.8 | 226.6 | 0.24 | 0.22 |

（高频能量 = Laplacian 方差，整帧，统一 1344×736，取 1/2.5/4 s 三帧均值）

#### 两条结论

1. **换成 sdpa 没有缩小与现网的差距**：SDPA/Pika 的比值与 FA/Pika 基本同分布（0.22–0.67 vs 0.24–0.80），
   三条还略微更低。**「我们用错了注意力后端」这个假设被排除。**

2. **sdpa 更慢**：墙钟 120.1 s vs 90.1 s（5 条里 3 条 +33%），所以即便为了对齐官方也没有理由换。

### 17.3 但 PSNR 给出一个重要警告

同一模型、同一 seed、只换后端，输出视频的 **PSNR 只有 19.38 / 21.31 / 20.46 / 24.46 / 22.93 dB** ——
和模型卡说的「换分片/算子 ≈27 dB」同量级。

人工看三格对比（左 FA / 中 SDPA / 右 现网 Pika，s8）：**左中两格的构图、姿态、器物几乎一样**，
差异集中在高频细节。也就是说：

> **后端的差异主要体现在细节/噪声层，而不是结构层；但 20 dB 级别的 PSNR 已经意味着
> 我们的产物与官方产物不能在像素级互相校验。** 任何"我们复现了官方质量"的说法都不成立 ——
> 只能各自评测。

### 17.4 诚实的当前结论

| 假设 | 状态 |
|---|---|
| Ulysses SP4 能带来质量提升 | ❌ 4 卡上装不下全量权重；SP2 实测 +43% 且 1080p OOM（§16 前的设计文档） |
| 换 sdpa 能缩小质量差距 | ❌ 本节已排除，且慢 33% |
| 我们能在单条片子上看出 HyperFlow > Pika | ❌ 三种配置下都没看出；高频能量反而普遍低于现网 |

**仍未被排除的两个可能**：(a) 现网 MaaS 的量化精度未知（若它跑的是低精度还能更"锐"，
说明这个指标奖励的是噪声而非细节）；(b) AA 的 1155 vs 1125 本来就是单条片子看不出的统计量。

#### 因此：在拿到盲评数据之前，不应以"质量更高"为由推动 HyperFlow 上线

它目前唯一可证的代价是 **+25% 墙钟 / +33% 去噪**，而收益无法量化。
