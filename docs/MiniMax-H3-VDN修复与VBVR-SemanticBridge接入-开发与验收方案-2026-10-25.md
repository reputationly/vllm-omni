# MiniMax-H3：一个镜像、三个阶段上线 —— Singularity v2 定位收尾 → Semantic Bridge → VBVR（含 VDN 回合修复 P1–P3）开发与验收方案 — 2026-10-25

> 给接手开发的 agent。**先通读全文再动手**；每一节的"改动规格"是定稿，不要自行换方案。
> 遇到与本文假设不符的代码现状（行号漂移除外），**停下来报告**，不要猜。
> 标 **【待负责人确认】** 的地方，按文中写明的默认值推进，但在报告里单独列出。

---

## 0. 目标与总原则

### 0.1 阶段划分（一个镜像）

| 阶段 | 内容 | 在哪跑 | 镜像 | 结束时的产出 |
|---|---|---|---|---|
| **阶段 1A** | Singularity v2 定位收尾（数值正确性、oracle 对照、图像条件复测）；**同时并行**开发 P1–P3、F1 工具、F2，并做功能验收 | 测试机，挂载源码 | 旧镜像 + 挂载 | 定位结论；全部代码合入且功能验收通过；**出唯一的新镜像** |
| **阶段 1B** | 新镜像替换现网（配置不变）→ v2 vs v1.3 效果 A/B → P1 A/B → 切底座、定 P1 默认值 | 测试机 A/B，现网灰度 | **新镜像** | 生产底座确定（v2 或 v1.3）；P1 默认值确定 |
| **阶段 2** | Semantic Bridge 效果 A/B（重点测它声称优化的场景）→ 开启 | 同上 | 同一镜像 | bridge 是否开启、默认 alpha |
| **阶段 3** | 在阶段 1B 选定的底座上烘焙 VBVR → 效果 A/B（重点测它声称优化的场景）→ 切换 | 同上 | 同一镜像 | VBVR 是否上线 |

**为什么能只出一次镜像：**

- **所有需要改代码的工作都放在出镜像之前（阶段 1A）**：P1–P3、F1 工具、F2 的代码，以及 v2 定位里可能牵出的代码问题。
- 出镜像前的**功能验收**（第 8 节）证明每个特性能正确开关、默认关闭时行为不变。
- 镜像出来之后的三个阶段**只改配置、只做效果 A/B**，不改代码。

如果 1B、2、3 的 A/B 暴露出必须改代码才能解决的问题，那是本方案之外的例外：停下来报告，由负责人决定重新出镜像还是放弃该特性。

### 0.2 合入镜像的代码项

镜像里合入五项代码：

| 编号 | 内容 | 形态 | 影响的任务 |
|---|---|---|---|
| P1 | VDN 文本状态行：加开关，可切到 OpenVDN 的做法 | 代码，**默认不变** | fl2va / ref2va（t2va 两种取值结果相同） |
| P2 | 我方 VDN 在 `VDNH3_ATTN` 下让出 `--lora-path` | 代码 | 只影响加载期 |
| P3 | `MiniMaxH3Attention.self.vdn` 槽位显式互斥 | 代码 | 只影响加载期 |
| F1 | VBVR LoRA 离线烘焙进 fl2va 制品 | 离线工具代码 + **新制品** | **仅 fl2va 部署形态**（该实例上的 t2va、fl2va 请求都带上） |
| F2 | Semantic Bridge 条件适配器 | 代码，**默认关闭** | **仅 fl2va 部署形态**（t2va、fl2va 两种任务） |

> **术语**：本文说的"fl2va"指**部署形态**，即 fl2va 分区的实例，它同时服务文生视频（t2va）和首尾帧生视频（fl2va）两种任务。VBVR 和 Semantic Bridge **只用在 fl2va 部署形态上，绝不用于 ref2va 部署形态或 ref2va 任务**。

镜像里所有新行为默认关闭或保持现状，各阶段的决定都通过配置生效：

| 阶段 | 决定 | 怎么生效（不出新镜像） |
|---|---|---|
| 1B | 生产底座切到 v2 | fl2va / ref2va 实例的模型路径和 `--lora-path` 换成 v2 修复版那一套 |
| 1B | P1 默认值切到 `encoder` | GPUStack 环境变量 `VLLM_OMNI_VDN_TEXT_STATE_ROWS=encoder` |
| 2 | 开启 Semantic Bridge | fl2va 实例 `--additional-config` 加 `semantic_bridge_path`（以及可选的默认 alpha），或由网关按请求下发 `semantic_bridge_alpha` |
| 3 | 上线 VBVR | fl2va 实例的模型路径换成 VBVR 制品 |
| 任意 | 回退 | 把对应配置改回去 |

因此新镜像替换现网、配置不变时，行为应与现在一致：P1 默认是 `prompt`；P2/P3 只改加载期控制流；F2 未配置；F1 只是一个现网不用的新目录。

## 1. 范围

**做**：阶段 1A 的 v2 定位收尾；P1、P2、P3、F1、F2 的代码与单测；F1 的制品；功能验收；出唯一的新镜像；三个阶段的效果 A/B 与配置切换建议；文档登记。

**不做**（看到了也不要顺手改）：

- 不切换 P1 的代码默认值。切换走第 0 节的环境变量，由负责人决定。
- 不把 `fl2va` 加进 `VDN_SUPPORTED_TASKS`，不动 `VLLM_OMNI_VDN_ALLOW_UNTRAINED_TASKS` 语义。
- 不动 AdaLN sidecar 的 `eligible` 条件。
- 不改上游 `vdnh3.py` / `vdnh3_attn.py` 的算法；P3 只在 `minimax_h3_transformer.py` 的 `enable_vdn` 开头加一个互斥检查。
- **VBVR、Semantic Bridge 只用于 fl2va 部署形态（含 t2va、fl2va 两种任务），不用于 ref2va 部署形态和 ref2va 任务**（第 6、7 节写了具体规则）。
- 不改部署 YAML 正文（只在报告里给出建议的配置变更）；不改 `/nfs-data/models` 下**已有**的目录，新产物一律建新目录。
- 不改网关（new-api）。F2 的请求字段要网关透传，这是**外部依赖**，在报告里列出即可。

## 2. 全局约束

1. **工作树里有别人未提交的改动**（`git status` 能看到 `omni_config.py`、`stage_config.py`、`data.py`、`diffusion_engine.py`、`convert_comfy_convrot_to_partition.py` 等被修改，还有一批未跟踪的 docs/tools/tests）。**只 `git add` 自己改的文件**，不要 `git add -A`，不要还原或格式化别人的改动。
2. **提交**：P2、P3、P1、F1（工具）、F2 各一个独立 commit；文档可以单独一个 commit。**不 push**。出包前由负责人确认。
3. **注释**：不要删除既有注释；合并重复声明时把两段注释合并保留。
4. **测试环境**：本机（Mac）没有 torch。单测与真机都在 GPU 机器的容器里跑，镜像
   `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-omni:arm64-a100-latest`。
   阶段 1A 用**挂载工作树源码**的方式（`2c242a84e` 的验证就是这么做的）；出包后，阶段 1B、2、3 一律用新镜像，**不挂源码**（第 9 节）。
5. **真机安全规则**完全照 `docs/MiniMax-H3-Singularity-v2-修复后续-交接-2026-10-24.md` §3 执行，重点：
   - 加载期间每 60 s 看 `free -g` 与 `/proc/pressure/memory`；`full avg10` 连续 3 次 > 50 或可用 < 25 GB 立即 `timeout 60 docker kill`，不重试，报告。
   - **禁止**加载 62 GB BF16 未剪枝 / 44 GB 未剪枝 INT8（会压垮主机），除非负责人明确同意。19.5 GiB 的 INT8 剪枝制品、38 GB 的 BF16 剪枝制品可以正常加载。
   - 一台机器同时只跑一个服务；不碰 `gpustack-worker`；`pkill -f` 用 `[x]` 写法。
   - 做完停掉自己起的容器，产物留着。
6. **md5 不能跨启动比较**：同步手册 §14 已证实同一镜像跨启动 md5 会变。凡是"逐位一致"的判定，只在**同一个服务实例内**做。所以 P1 和 F2 都设计了请求级开关，用来在同一实例内做 A/B。
7. **许可**：VBVR 声明 Apache-2.0，但它是 MiniMax-H3 的衍生物；Semantic Bridge 适用 MiniMax H3 Community License。H3 许可有地域限制（部署档注释已写明），商用前过法务。agent 不需要处理，只在报告里提一句。

---

## 3. P1 — 文本状态行：加开关对齐 OpenVDN（默认不变）

### 3.1 问题与证据

VDN 线性分支的两个方向扫描都从 `0.5 * S_text` 起步，`S_text` 由"prompt 行"一次性写入。三方取的行：

| 实现 | 取哪些行 | 依据 |
|---|---|---|
| OpenVDN 参考实现 | 文本编码器的**全部输出行** `[0, text_len)`，含 `<Picture i>` 的 vision token | `src/inference/render.py` 把 diffusers 的 `text_indices` 交给 `layout_from_indices`；diffusers `before_denoise.py` 里 `text_indices = torch.arange(num_text_tokens)`；`src/models/hybrid_attention.py` 用 `layout.text_range` 切 `text_x` / `text_qkv_raw`；`layout_from_indices` 还要求这些行连续，否则报错 |
| 上游 `VDNH3_ATTN` | `k[:window.text_len]`，`text_len = text_pos.shape[0]`，即 `[0, text_len)` | `vdnh3.py` `VDNLinearBranch.forward`（约 566–569 行）；`minimax_h3_transformer.py` `_vdn_window` 调用处（约 2140–2143 行） |
| **我方 `VDN_WINDOW_ATTN`** | 只取 `token_tags == 1`（TEXT）的行 | `denoise_loop.py::_prompt_rows`（39–65 行）；而 `pipeline_minimax_h3.py` 3326–3327 行用编码器 tags 覆盖文本区，vision token 被写成 VIDEO(0)，于是被排除 |

- t2va：文本区全是 TEXT，三方取到的行**完全相同**。
- fl2va / ref2va：我方少了 vision token 那些行，和官方数值不同。

### 3.2 改动规格

**新增一个"文本状态行策略"，两个取值：**

| 取值 | 含义 | 返回 |
|---|---|---|
| `prompt` | 现状：只取 TEXT tag 行 | 连续时 `(start, stop)`，否则行索引 `Tensor`（与现在 `_prompt_rows` 完全相同） |
| `encoder` | 官方：整个文本编码器块 | 恒为 `(0, text_len)`；`text_len == 0` 时为 `None` |

**取值来源（优先级从高到低）：**

1. 请求级 `extra_args["vdn_text_state_rows"]`：**仅当**进程环境 `VLLM_OMNI_VDN_TEXT_STATE_AB=1` 时接受；否则请求里出现该字段一律 `OmniClientError`（400），报错信息写明需要哪个环境变量。部署里没有 VDN（`self._vdn is None`）时出现该字段，同样 400。
2. 进程级环境变量 `VLLM_OMNI_VDN_TEXT_STATE_ROWS`，取值 `prompt` | `encoder`，**缺省 `prompt`**。
3. 非法取值：环境变量非法 → **启动时** `ValueError`；请求值非法 → 400。

请求级开关只用于评测，现网不开 `VLLM_OMNI_VDN_TEXT_STATE_AB`。

**代码落点：**

1. `vllm_omni/diffusion/models/minimax_h3/denoise_loop.py`
   - 新增常量与解析函数（名字照写，便于检索）：

     ```python
     VDN_TEXT_STATE_ROWS_ENV = "VLLM_OMNI_VDN_TEXT_STATE_ROWS"
     VDN_TEXT_STATE_AB_ENV = "VLLM_OMNI_VDN_TEXT_STATE_AB"
     VDN_TEXT_STATE_ROWS_MODES = ("prompt", "encoder")

     def resolve_vdn_text_state_rows(value: str | None) -> str:
         """None -> process default from the env (default "prompt"); validates either."""

     def _vdn_text_rows(token_tags: torch.Tensor, text_len: int, mode: str) -> tuple[int, int] | torch.Tensor | None:
         """"prompt" -> _prompt_rows(token_tags) unchanged; "encoder" -> (0, text_len), as OpenVDN."""
     ```

   - `_prompt_rows` **保持原样不动**（现有单测锁着它）；在它的 docstring 末尾补一段：说明 OpenVDN 与上游取的是整个编码器块，指向本文档和 `encoder` 模式。
   - `MiniMaxH3DenoiseBranch.__init__` 增加关键字参数 `vdn_text_state_rows: str | None = None`；268–271 行改为：

     ```python
     mode = resolve_vdn_text_state_rows(vdn_text_state_rows)
     prompt_rows = _vdn_text_rows(token_tags, text_len, mode)
     ```

     其余（上传到 device、写进 `static_kwargs["packed_seq_params"]["vdn_text_span"]`）不变。`encoder` 模式返回 slice，天然走 `vdn_hybrid.readout` 与 `_local_text_rows` 的 slice 分支（含 Ulysses 行分片路径），**不需要改 `vdn_hybrid.py` / `vdn_branch.py`**。

2. `vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py`
   - **启动时**（`self._vdn` 解析完之后，约 1916 行附近）：若 `self._vdn is not None`，调用 `resolve_vdn_text_state_rows(None)` 校验环境变量，并 `logger.info` 一次：
     `VDN text-state rows: default=<mode>, per-request override <enabled|disabled>`。
   - **请求解析**：在 `_prepare_encoder_conditioning_inputs` 组装 context 的地方（约 4590–4627 行，和 `"sampler": sampler` 同一个字典）加
     `"vdn_text_state_rows": self._resolve_request_vdn_text_state_rows(extra)`。
     新方法按上面的优先级与报错规则实现；未提供时返回 `None`（表示用进程默认值）。
   - **透传**：`_denoise_kwargs`（约 4713 行）照 `"sampler"` 的写法加
     `"vdn_text_state_rows": context.get("vdn_text_state_rows")`；`diffuse`（约 3471 行）、`_build_denoise_inputs`（约 3143 行）
     增加 `vdn_text_state_rows: str | None = None`，一路传到唯一的 `MiniMaxH3DenoiseBranch(...)` 构造（约 3328 行）。
     **必须检查所有调用者**：`forward` 里的普通路径、`diffuse_continuation`、step 模式（约 4916 行
     `self._build_denoise_inputs(**self._denoise_kwargs(context), ...)`）。参数默认 `None`，漏传不会报错，只会**静默退回进程默认**，所以要用单测锁住（3.3 第 4 条）。
   - 每个请求打一行 `logger.debug`：`VDN text-state rows: mode=<m> rows=<n> (prompt-tagged <k>)`，用于真机核对开关确实生效。真机验收时临时提到 info，验完改回 debug。

3. 文档
   - `recipes/MiniMaxAI/MiniMax-H3-VDN.md`：在 Constraints 表后加一小节 "Text-state rows"，写清两个取值、两个环境变量、默认值，以及"t2va 两种取值逐位一致；fl2va/ref2va 不同；默认是否切换待 A/B"。
   - 同步手册 `docs/vLLM-Omni上游同步操作手册-2026-10-12.md` 的已知分叉点：登记"我方 VDN 文本状态行默认与 OpenVDN/上游不同，开关为 `VLLM_OMNI_VDN_TEXT_STATE_ROWS`"。

### 3.3 单测

文件：`tests/diffusion/models/minimax_h3/test_minimax_h3_vdn_prompt_rows.py`（扩展，CPU）

1. **t2va 两种模式结果相同**：tags `[1]*7 + [2]*3 + [0]*12`，`text_len=7`。`prompt` 与 `encoder` 都返回 `(0, 7)`。
2. **fl2va 交错**：tags `[1,1,0,0,0,1,1,1] + [0]*4(cond) + [2]*3 + [0]*12`，`text_len=8`。`prompt` 返回 `tensor([0,1,5,6,7])`（与现有 `_prompt_rows` 逐元素相等）；`encoder` 返回 `(0, 8)`。
3. **ref2va 交错**（多张参考图，vision 块夹在文本中间）：`encoder` 返回 `(0, text_len)`，且**不包含**文本区之后的参考 audio 行（tag 2）与参考 visual 行。
4. **透传锁定**：用 `monkeypatch` 包住 `MiniMaxH3DenoiseBranch.__init__` 记录参数，调用 `pipeline._build_denoise_inputs(..., vdn_text_state_rows="encoder")`，断言构造时收到 `"encoder"`。构造完整 pipeline 太重的话，至少对 `_denoise_kwargs` 断言 key 存在并原样透传。
5. **解析规则**：
   - 环境变量未设 → `prompt`；设成 `encoder` → `encoder`；设成 `foo` → `ValueError`。
   - 请求带字段但 `VLLM_OMNI_VDN_TEXT_STATE_AB` 未设 → `OmniClientError`；设了 → 生效；请求值 `foo` → `OmniClientError`。
6. **与上游语义一致**：`encoder` 模式的结果等于上游 `VDNH3_ATTN` 用的 `slice(0, text_pos.shape[0])`。直接用同一个 packed 字典的 `text_pos` 构造。

有 OpenVDN checkout（`VDN_REFERENCE_ROOT`）时再加一条**可跳过**的 parity 用例，扩展 `test_minimax_h3_vdn_branch_parity.py`：同一组随机权重，我方 `VDNLinearBranch` 用 `encoder` 模式选出的行作 `text_x/text_qkv_raw`，OpenVDN `BidirectionalLinearBranch` 用 `x[text_start:text_end]`。文本区里放交错的"vision"行，两边输出满足该文件现有的容差。

### 3.4 真机验收

- 功能验收：第 8.3 节组 A（阶段 1A，出镜像前）。
- 效果 A/B：第 11.2 节（阶段 1B，在选定的底座上）。

---

## 4. P2 — 我方 VDN 在 `VDNH3_ATTN` 下让出 `--lora-path`

### 4.1 问题与证据

- 上游一侧早已修过：`vdnh3.VDNCheckpoint.from_od_config` 在后端不是 `VDNH3_ATTN` 时返回 `None`（`2c242a84e`），并有单测 `test_minimax_h3_vdn_isolation.py`。
- **我方一侧没做**：`vdn.py::resolve_vdn_checkpoint`（766–797 行）不看后端，只要目录里有 `model_spec.json` 和 `linear_branch/model.safetensors` 就认领。
- 触发路径：`--diffusion-attention-backend VDNH3_ATTN`，并且 `--lora-path` 指向本地的 `stage-dmd-step-250` 目录（上游文档支持这种写法）。
  → `pipeline_minimax_h3.py` 约 1895 行上游类认领，执行 `transformer.enable_vdn(...)`；
  → 约 1916 行我方类也认领；
  → 约 1941 行 `validate_hybrid_runtime(attention_backend="VDNH3_ATTN")` 抛 `ValueError`，服务起不来。
- 传 Hub repo id 或 release 根目录时，我方 `from_path` 返回 `None`，所以不会触发。

### 4.2 改动规格

文件：`vllm_omni/diffusion/models/minimax_h3/vdn.py`

- 在 `resolve_vdn_checkpoint` 取到非空 `lora_path` 之后、调用 `VDNCheckpoint.from_path` 之前加：

  ```python
  # The upstream implementation owns --lora-path under its own backend
  # (vdnh3.VDNCheckpoint.from_od_config); claiming it here as well would
  # build both and then refuse the backend in validate_hybrid_runtime.
  if _resolve_dit_attention_backend(od_config) == UPSTREAM_VDN_BACKEND:
      return None
  ```

  - `UPSTREAM_VDN_BACKEND = "VDNH3_ATTN"` 定义为模块常量，加进 `__all__`。
  - `_resolve_dit_attention_backend` 从 `vllm_omni.diffusion.models.minimax_h3.fasth3` 导入。照本文件已有写法放在函数内部导入，避免循环导入。

- **只对 `VDNH3_ATTN` 让出，不要写成 `!= "VDN_WINDOW_ATTN"`**。原因：`FLASH_ATTN` 等稠密后端配 VDN 目录属于部署配错，必须由 `validate_hybrid_runtime` 在启动时**响亮拒绝**（部署档硬约束 1）。如果我方在稠密后端下也返回 `None`，`--lora-path` 会落到动态 LoRA 路径，可能**静默**跑出稠密底座。
- `_vdn_ref` 也走同一个函数（约 1957 行），自动覆盖，不需要另改。

### 4.3 单测

文件：`tests/diffusion/models/minimax_h3/test_minimax_h3_vdn_isolation.py`（扩展，CPU）

od_config 桩沿用文件里现成的 `SimpleNamespace(lora_path=..., diffusion_attention_config=SimpleNamespace(default=SimpleNamespace(backend=...), per_role={...}))`；transformer 桩用 `SimpleNamespace(arch=SimpleNamespace(attention_head_dim=128, num_layers=50))`。

1. default 为 `VDNH3_ATTN`：`monkeypatch` 把 `vdn.VDNCheckpoint.from_path` 换成直接抛 `AssertionError`。`resolve_vdn_checkpoint` 返回 `None`，且 `from_path` **没被调用**。
2. default 为 `FLASH_ATTN`、`per_role={"self": SimpleNamespace(backend="VDNH3_ATTN")}` → 同样返回 `None`（per_role 优先）。
3. 参数化 `VDN_WINDOW_ATTN`、`FLASH_ATTN`、空字符串：`from_path` 换成返回哨兵对象，`vdn.check_bake_agreement` 换成空操作。返回值**就是哨兵**，即仍然认领。
4. `lora_path=None` → `None`（回归保护）。

### 4.4 验收

- 上面 4 条加上 `pytest tests/diffusion/models/minimax_h3 -k "vdn or vdnh3"` 全绿。基线里本来就失败的用例，按同步手册的"既存失败"清单逐条对照，**不允许新增失败**。
- 真机：第 8.3 节组 D 的"ref2va 回归"和组 A 的启动顺带覆盖（`VDN_WINDOW_ATTN` 照常认领）。
- `VDNH3_ATTN` 的真机启动烟测要加载 62 GB 原版 BF16，按第 2 节第 5 条**默认不做**。负责人同意后才做，并在报告里标明。

---

## 5. P3 — `self.vdn` 槽位显式互斥

### 5.1 问题与证据

- `minimax_h3_transformer.py` `MiniMaxH3Attention.__init__`（580–590 行）里 `self.vdn` 被声明了两次，类型标注不同（上游 `VDNH3HybridAttention`、我方 `VDNHybridAttention`）；forward（873–974 行）靠 `isinstance` 分派。
- `enable_vdn_branch`（626–653 行）看到 `self.vdn is not None` 就 `return`。上游类先占了槽位时，我方转换会**静默**变成空操作。
- 上游 `enable_vdn`（655–667 行）直接覆盖 `self.vdn`。我方先占了槽位时，会被**静默**替换。
- 同步手册 §5.3 写的是"两条路径不共用状态"，与代码不符。

目前这个问题被 P2 的启动报错提前挡住，没有实际事故；P2 修好后这道"意外的保护"就没了，所以 P3 必须和 P2 一起合入。

### 5.2 改动规格

文件：`vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py`

1. `__init__`：两处声明合并成一处

   ```python
   self.vdn: VDNH3HybridAttention | VDNHybridAttention | None = None
   ```

   两段原注释合并保留，并补一句："两个实现共用这个槽位，由 `enable_vdn` / `enable_vdn_branch` 保证互斥"。`self._prefix`、`self._vdn_prefix`、`self._vdn_arch` 都保留。

2. `enable_vdn_branch` 开头改为：

   ```python
   if isinstance(self.vdn, VDNHybridAttention):
       return  # idempotent, as before
   if self.vdn is not None:
       raise ValueError(
           f"{self._vdn_prefix} already carries {type(self.vdn).__name__} (VDNH3_ATTN); "
           "one attention layer cannot run both VDN implementations"
       )
   ```

3. 上游 `enable_vdn` 开头加对称检查，**放在后端名检查之前**，这样不起 VDNH3 后端也能测：

   ```python
   if self.vdn is not None:
       raise ValueError(
           f"{self._prefix} already carries {type(self.vdn).__name__}; "
           "one attention layer cannot run both VDN implementations"
       )
   ```

   这是本轮唯一一处改上游函数的地方，要在同步手册的分叉点里登记。

4. **不要**给 `enable_vdn_branch` 加"后端必须是 `VDN_WINDOW_ATTN`"的检查。后端校验在 pipeline 层的 `validate_hybrid_runtime`；现有 wiring 测试构造的 attention 不一定解析到这个后端，加了会把它们打红。

5. 同步手册 §5.3：把"两条路径不共用状态"更正为"两条路径共用 `MiniMaxH3Attention.vdn` 槽位，互斥由 `enable_vdn` / `enable_vdn_branch` 的显式检查保证（2026-10-25 P3）"。**保留原句，加删除线或更正注记**，不要直接覆盖。

### 5.3 单测

文件：`tests/diffusion/models/minimax_h3/test_minimax_h3_vdn_wiring.py`（扩展；沿用文件里的 `distributed` fixture 与 `_arch()`，需要 GPU）

1. **我方先、上游后**：`attn.enable_vdn_branch()` 之后调 `attn.enable_vdn(config)` → `ValueError`，且 `attn.vdn` 仍是原来那个 `VDNHybridAttention` 对象（`is` 判断）。`config` 用 `vdnh3.VDNConfig(...)` 随便填合法值，因为互斥检查在后端检查之前。
2. **上游占位、我方后**：不起 VDNH3 后端。用一个 `nn.Module` 子类桩赋给 `attn.vdn`（模拟非 `VDNHybridAttention` 的占位），再调 `enable_vdn_branch()` → `ValueError`，并且 `attn.out_proj.reduce_results` **仍为 True**（没有半途改动）。
3. 现有 `test_enabling_is_idempotent` 保持通过（我方重复调用仍是幂等）。

### 5.4 验收

上面 3 条加上整个 `-k "vdn or vdnh3"` 套件，与基线相比不新增失败；真机由第 8.3 节的启动检查覆盖。

---

## 6. F1 — VBVR LoRA：离线烘焙进 fl2va 制品

### 6.1 事实（已核对，开工时复核 sha256 即可）

- 来源：ModelScope `LiconStudio/Minimax-H3-VBVR`，文件 `H3-Licon-VBVR-I2V.safetensors`，149,238,584 字节，
  sha256 `19ba9d18c06eaecebd11c1ca1d27a0277f414d43370124e3cfcb33a113e9f886`。
- 格式：kohya 风格，600 个张量，全部 BF16：
  - `lora_unet_blocks_{N}_attn_qkv_proj.{lora_down.weight [16,5376], lora_up.weight [21504,16], alpha []}`
  - `lora_unet_blocks_{N}_attn_out_proj.{lora_down [16,7168], lora_up [5376,16], alpha}`
  - `lora_unet_blocks_{N}_mlp_fc1.*`、`lora_unet_blocks_{N}_mlp_fc2.*`
  - N = 0..49；**不碰 AdaLN**，所以和 r8 剪枝底座兼容，不需要曲线投影。
- 元数据：`ss_minimax_h3_task=fl2va`、`ss_network_dim=16`、`ss_network_alpha=16`（合并系数 1.0）、`ss_minimax_h3_shift_video=12.0`、`ss_minimax_h3_video_only=True`、训练底座 `minimax_h3_fl2va_bf16.safetensors`（ComfyUI 格式，非 ConvRot）、训练数据 185 个 VBVR 子集，全部 512×512、5 帧。
- 布局差异：ComfyUI 的 `attn.qkv_proj` 按 `[全部 q; 全部 k; 全部 v]` 排，我方分区按头分组 `[q_g, k_g, v_g]`（`tools/minimax_h3/convert_comfy_convrot_to_partition.py` 27–29 行、`plain_to_grouped` 114–118 行；heads=56、head_dim=128，7168 = 56×128，21504 = 3×7168）。ComfyUI 的 `mlp.fc1` 与我方原生布局一致（转换工具没有交换 fc1 的两半）。

### 6.2 前置核验（不通过就停，报告）

烘焙前必须确认 LoRA 的 qkv 行顺序确实是 plain。LoRA 的 `lora_up` 行序由训练底座决定，现在只是从"训练底座是 ComfyUI 格式"推断出来的。

1. **读 ComfyUI 源码**：找 ComfyUI 的 MiniMax-H3 模型实现里 `qkv_proj` 输出的切分方式（是 `chunk(3)` 还是按头 `view(heads, 3, d)`），以及 `fc1` 的 gate/up 顺序。把文件和行号记进报告。
2. **数值核验（能拿到底座就做）**：如果能拿到 ComfyUI 格式的 FL2VA BF16 底座，可以用 HTTP range 只读 header 和少数几个张量。照 `tools/minimax_h3/verify_partition_against_comfy.py` 的做法，对 blocks 0/25/49 检查 `plain_to_grouped(comfy_qkv) == 官方 FL2VA 分区 qkv`（bf16 噪声以内），同时比较 `fc1` 是否逐位一致。拿不到底座就跳过这一步，在报告里说明。**不要自己拼底座的 URL**，找不到就问负责人。
3. 1 和 2 任一结果与"qkv 是 plain、fc1 不换半区"矛盾 → 停，报告。

### 6.3 新工具：`tools/minimax_h3/bake_comfy_lora.py`

照 `tools/minimax_h3/bake_vdn_adapters.py` 的结构写（逐分片流式、写 stamp、复制或链接兄弟组件、`--dry-run`）。

**命令行：**

```text
--src          原生命名的 BF16 分区根目录（含 transformer/）
--lora         kohya 格式 LoRA safetensors
--dst          输出分区根目录（必须不存在）
--strength     合并系数乘子，默认 1.0
--heads        默认 56
--head-dim     默认 128
--link-siblings  text_encoder/VAE 等用软链接
--dry-run      解析并校验，不写盘
--self-test    合成张量自检，不读真实文件
```

**行为（逐条实现，逐条有测试）：**

1. **键映射**：`lora_unet_blocks_{N}_attn_qkv_proj` → `blocks.{N}.attn.qkv_proj.weight`；`_attn_out_proj` → `blocks.{N}.attn.out_proj.weight`；`_mlp_fc1` → `blocks.{N}.mlp.fc1.weight`；`_mlp_fc2` → `blocks.{N}.mlp.fc2.weight`。LoRA 里出现任何映射不了的键 → 报错退出，不要跳过。
2. **增量**：`delta = (lora_up.float() @ lora_down.float()) * (alpha / rank) * strength`。`alpha` 按**每个模块自己的** `.alpha` 张量读，`rank = lora_down.shape[0]`；缺 `.alpha` 时用元数据 `ss_network_alpha`，两者都没有就报错。
3. **qkv 重排**：对 qkv 先把 `lora_up` 的行做 `plain_to_grouped(lora_up, heads, head_dim)`，再相乘（行置换和矩阵乘可交换，结果等于先算 plain delta 再重排）。`plain_to_grouped` **从 `convert_comfy_convrot_to_partition.py` 导入**（照 `project_vdn_turbo_to_pruned_curve.py` 用 `sys.path.insert` 的写法），不要复制一份。
4. **合并**：`(W.float() + delta).to(W.dtype)`，只做一次 bf16 舍入。增量形状与底座不一致 → 报错。
5. **底座检查（任一不满足就报错退出）**：
   - `transformer/config.json` 里有 `quantization_config`，或目标张量 dtype 不是浮点 → 拒绝（INT8 不能直接加 BF16 增量，必须先烘焙再量化）。
   - 底座键名是 diffusers 风格（出现 `transformer_blocks.`、`attn.to_q`）→ 拒绝，提示先用 `tools/minimax_h3_turbo/convert_pruned_to_partition.py` 转成原生命名。
6. **完整性**：每个 LoRA 模块必须**恰好**命中一个底座张量；结束时有没命中的模块 → 报错，且不写 stamp。非目标张量逐字节原样写出。
7. **stamp**：在输出的 `transformer/config.json` 里追加
   `"comfy_lora_baked": [{"name": "<文件名>", "sha256": "<lora 文件 sha256>", "strength": <float>, "source": "<绝对路径>", "base": "<src 绝对路径>", "baked_at": "<时间>"}]`
   （已有这个列表就追加一项）。**保留**已有的 `vdn_baked_adapters`、`_curve_fit` 等字段。离线量化器会原样复制 `config.json`，所以 stamp 能保留到 INT8 制品里。
8. **统计**：对每个目标张量打印 `||ΔW|| / ||W||`；最后打印分位数（min / p50 / p99 / max），写进报告。

### 6.4 单测：`tests/tools/test_bake_comfy_lora.py`（CPU）

用两层、小维度的合成分区（heads=2、head_dim=4、hidden=8，用 `--heads` / `--head-dim` 传入）：

1. qkv：`bake(grouped_base) == plain_to_grouped(plain_base + plain_delta)`（fp32 误差 ≤ 1e-6，bf16 写出后逐位相等）。
2. out_proj / fc1 / fc2：直接相加，fc1 **不**交换两半。
3. 每个模块用不同的 alpha，以及 `strength=0.5`，合并系数都正确。
4. 拒绝场景各一条：INT8 底座、diffusers 命名底座、LoRA 里有未知键、LoRA 模块命中不到张量、形状不匹配。
5. stamp 写入，而且原有 `vdn_baked_adapters` 字段原样保留。
6. 非目标张量逐字节一致。
7. `--dry-run` 不产生任何文件。

### 6.5 制品链路

**烘焙底座 = 阶段 1B 选定的生产底座。** 阶段 1A 的功能验收先在 v2 修复版这条线（10-24 交接文档里的"生产候选"）上出一份，用来验证工具和加载流程；如果阶段 1B 最终选了 v1.3，阶段 3 开始时在 v1.3 上重新烘焙一份（见本节末尾）。v2 修复版的命令：

```bash
# 1. 烘焙（BF16，含 VDN 适配器的那一层）
python3 tools/minimax_h3/bake_comfy_lora.py \
  --src  /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN \
  --lora /nfs-data/models/Minimax-H3-VBVR/H3-Licon-VBVR-I2V.safetensors \
  --dst  /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-VBVR \
  --link-siblings
# 2. 量化（与现有 fixbias-VDN-INT8 完全同参）
python3 vllm_omni/quantization/tools/quantize_minimax_h3_int8.py \
  --src /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-VBVR \
  --dst /nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-VBVR-INT8 \
  --activation-scheme weight_only
```

- 先用 `--dry-run` 跑一遍。BF16 剪枝底座约 38 GB，烘焙按分片流式处理，峰值约一个分片；量化前看一眼量化器的内存行为，遵守第 2 节第 5 条。
- 量化后检查 `config.json`：`quantization_config.ignored_layers` 与 `MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8` **完全一致**；`comfy_lora_baked`、`vdn_baked_adapters` 两个 stamp 都在。
- 服务时 `--lora-path` 用与底座配套的 `/nfs-data/models/VDN-MiniMax-H3/stage-dmd-step-250-curve-v2-baked`（只有 `linear_branch`）。
- **只做 fl2va 形态**：不要给这个新制品建 `-ref2va` 形态目录，也不要把它的分片硬链接进任何 ref2va 目录。ref2va 继续用原来的目录。
- 如果阶段 1B 选了 v1.3：先用 `vdn_baked_adapters` stamp 找到 v1.3 的 BF16 VDN 烘焙分区（`grep -l vdn_baked_adapters /nfs-data/models/*/transformer/config.json`），找不到就停下报告；`--lora-path` 换成 `curve-fl2va-baked2`。

**t2va（已确认）**：VBVR 烘焙进 fl2va 部署形态的权重后，这个实例上的 t2va 和 fl2va 请求**都带上 VBVR**，这是预期行为。所以阶段 3 的重点集和回归集都要覆盖 t2va（第 13 节）。

**【待负责人确认 D3：强度】** 默认只出 `strength=1.0` 一份制品。要试 0.5，就另出一份 `-VBVR0.5-INT8`（每份约 19.5 GB）。

### 6.6 风险（写进报告，不需要处理）

- VBVR 是在官方 FL2VA 稠密底座上训练的，没见过 Singularity 微调、VDN 混合注意力和 DMD 8 步蒸馏。另外 VDN 线性分支读的是原始 q/k/v，qkv 的增量也会改变分支的输入。
- **底座权重的来源**（与部署形态、任务无关；VBVR 始终只用在 fl2va 部署形态上）：Singularity 是社区把官方分区融合后再微调的权重。v1.3 的 DiT 权重全部取自官方 FL2VA 分区；v2 的 DiT 权重里，block 0–24 取自官方 **Ref2VA 分区**、block 25–49 取自 FL2VA 分区，时间嵌入和 AdaLN 也取自 Ref2VA 分区（定位文档 §3.2）。也就是说，即使 v2 以 fl2va 形态部署，它有一半 block 的权重也不是 VBVR 训练时见过的 FL2VA 权重。所以如果阶段 1B 选了 v2，阶段 3 要特别留意 VBVR 是否生效、有没有副作用。
- 训练数据是 512px、5 帧的推理类短片，只监督视频，所以对 768p/1080p 长片和音频的影响未知。

---

## 7. F2 — Semantic Bridge：fl2va 条件适配器（默认关闭）

### 7.1 事实（已核对）

- 来源：HuggingFace `speach1sdef178/MiniMax-H3-Semantic-Bridge`，文件 `MiniMaxH3_SemanticBridge_v1.safetensors`，11,023,032 字节，
  LFS sha256 `ac0dc8ac05f545ebdee12e2fcebe4515b049f9cfd9558eb4887a9bf3fd6d562e`（同仓库 `SHA256SUMS.txt` 可以交叉核对）。
- 张量（F16）：`fc1.weight [512,5120]`、`fc1.bias [512]`、`fc2.weight [512,512]`、`fc2.bias [512]`、`fc3.weight [5120,512]`、`fc3.bias [5120]`。
- 算法照抄作者的 ComfyUI 节点 `nodes.py`（在仓库的 `MiniMax_H3_Semantic_Bridge_v1.0.zip` 里），**逐行对齐**：

  ```text
  h        = native.float()                                  # [L, 5120]
  x        = h / sqrt(mean(h^2, -1) + 1e-6)                  # _rms_normalize
  p        = fc3(silu(fc2(silu(fc1(x)))))                    # fp32 权重
  per_token: p = p * (rms(h) / rms(p)), rms(t) = sqrt(mean(t^2, -1) + 1e-8)
  global   : p = p * (sqrt(mean(h^2) + 1e-8) / sqrt(mean(p^2) + 1e-8))
  none     : p 不变
  out      = (h + alpha * (p - h)).to(native.dtype)
  ```

- 作用范围：节点对整个条件张量 `[B, T, 5120]` 做变换，FL2VA 时包括首帧/尾帧图片在 Qwen3-VL 里产生的 vision token。只改正向条件；我们现网是 cfg 蒸馏的 8 步，本来就只有一路正向。
- 作者声明的适用范围是 FL2VA 和普通文本条件，**不支持 Ref2VA**（实测带参考音频时口型变差）。按本轮规划，我们**只在 fl2va 部署形态上开，覆盖 t2va 和 fl2va 两种任务**；ref2va 一律不开。t2va 时条件里只有文本行，fl2va 时还包括关键帧的 vision token，两种情况都作用于全部行，与节点一致。

### 7.2 改动规格

1. **新模块** `vllm_omni/diffusion/models/minimax_h3/semantic_bridge.py`
   - `class MiniMaxH3SemanticBridge(nn.Module)`：三层 `nn.Linear`（5120→512→512→5120）+ SiLU，权重加载成 **fp32**。
   - `@classmethod from_file(path, device) -> MiniMaxH3SemanticBridge`：严格校验 6 个键和形状（与节点的检查一致），多键、缺键、形状不对 → `ValueError`；启动日志打出文件 sha256。
   - `apply(hidden: Tensor[L, 5120], *, alpha: float, magnitude_match: str) -> Tensor`：按 7.1 的公式实现。**`alpha == 0` 时原样返回输入对象**（不做任何计算，保证逐位不变）。最后一维不是 5120 → `ValueError`。
   - 用 `torch.inference_mode()`，不用 vLLM 的并行线性层，不接受 `quant_config`。

2. **加载**（`pipeline_minimax_h3.py` 的 `__init__`，照 `latent_upscaler` 的配置读取方式）：
   - 读 `od_config.additional_config` 的三个键：`semantic_bridge_path`（有它才启用）、`semantic_bridge_default_alpha`（默认 `0.0`）、`semantic_bridge_default_magnitude_match`（默认 `"per_token"`）。
   - 配了 path 但部署的 partition 不是 fl2va（例如 ref2va 形态）→ **启动时报错**，防止误配到 ref2va 实例。
   - 存放方式：**不要注册成 pipeline 的子模块**。照 `_adaln_sidecar_candidate` 的先例用 `object.__setattr__(self, "_semantic_bridge", bridge)`，这样它不进 `load_weights` 的统计，不受 CPU offload、编译、权重加载流程影响。权重常驻 `self.device`，约 22 MB。
   - 启动日志一行：`Semantic Bridge: <path> sha256=<...> default_alpha=<a> mode=<m> tasks=[t2va, fl2va]`。

3. **请求字段**（`extra_args`，扁平键）：
   - `semantic_bridge_alpha`：float，范围 [0, 1]；
   - `semantic_bridge_magnitude_match`：`per_token` | `global` | `none`。

   **生效规则**（实现成一个方法 `_resolve_semantic_bridge(task, extra) -> tuple[float, str] | None`）：

   | 情况 | 结果 |
   |---|---|
   | 未配置 bridge，请求带了 `semantic_bridge_*` | 400：`Semantic Bridge is not configured on this server` |
   | task 不在 {t2va, fl2va}，请求**显式**带了 alpha > 0 | 400：`Semantic Bridge supports t2va and fl2va only`（启动检查保证 bridge 只装在 fl2va 部署形态上，正常不会走到这里，这一条是兜底） |
   | task 不在 {t2va, fl2va}，请求没带 | 不生效（服务端默认 alpha 也不作用） |
   | task ∈ {t2va, fl2va} | alpha = 请求值，否则服务端默认值；mode 同理。alpha == 0 → 不生效 |
   | alpha 不在 [0, 1]，或 mode 非法 | 400 |
   | 生效时请求还带了 `continuation_prompts` / 续写模式 | 400：v1 不支持（续写窗口的 prompt 走另一条编码路径，不经过下面的插入点） |

4. **插入点**：`_prepare_encoder_conditioning_inputs`（约 4381 行起）。本地编码和外部编码 stage 两条路径都在这里汇合，step 模式也从这里取 context。在组装 `"text_embeddings"`（约 4595 行）的地方改成：

   ```python
   text_embeddings = conditioning.hidden_states.to(device=self.device, dtype=torch.bfloat16)
   bridge = self._resolve_semantic_bridge(task, extra)
   if bridge is not None:
       text_embeddings = self._semantic_bridge.apply(text_embeddings, alpha=bridge[0], magnitude_match=bridge[1])
   ```

   - 作用于**全部** `L` 行（与节点一致，含 vision token），`text_tags` 不变。
   - 每个 DiT rank 都会执行这个函数，各自用相同输入算，不做广播。验收时检查各 rank 结果一致（8.4 的 F2-4）。
   - 每个请求打一行 debug：`Semantic Bridge applied: task=fl2va alpha=<a> mode=<m> rows=<L>`；真机验收时临时提到 info。

5. **与其它特性的关系**（只确认，不改代码）：
   - VDN：文本状态读的是 DiT 内部文本行的激活，自然拿到桥接后的条件，没有冲突。
   - P1：彼此独立。
   - F1：彼此独立，可以同时开。

6. **文档**：
   - `recipes/MiniMaxAI/MiniMax-H3-VDN.md`（或 H3 主 recipe）加一节 "Semantic Bridge (fl2va deployment: t2va + fl2va)"：配置键、请求字段、拒绝规则、来源与许可。
   - 同步手册登记为我方特性。

### 7.3 单测：`tests/diffusion/models/minimax_h3/test_minimax_h3_semantic_bridge.py`（CPU）

1. **与节点逐行对齐**：测试里放一份照抄节点的参考实现（`_rms_normalize` / `_magnitude_match` / 混合），随机权重、随机 `[37, 5120]` 输入，三种 mode 各比一次：fp32 误差 ≤ 1e-6；转回 bf16 后逐位相等。
2. `alpha=0` → 返回的就是输入对象（`is`），并且 `torch.equal`。
3. `from_file`：合成的 safetensors 缺键、多键、形状不对 → `ValueError`；正确文件加载后权重 dtype 是 fp32。
4. `_resolve_semantic_bridge` 覆盖 7.2 第 3 条表格的每一行。
5. 配了 path 但 partition ≠ fl2va → 启动报错（构造 pipeline 太重的话，把这段检查抽成纯函数来测）。

### 7.4 制品

- 下载到 `/nfs-data/models/MiniMax-H3-Semantic-Bridge/`：`MiniMaxH3_SemanticBridge_v1.safetensors`、`SHA256SUMS.txt`、`LICENSE.md`、`NOTICE.txt`。核对 sha256。
- 正式部署只需要 safetensors；但阶段 2 的 A/B 要用作者的 `examples/*/prompt.txt` 和 `research/datasets/*.json` 当 prompt 来源，这两部分另外下载到 `/nfs-output/vdn-h3/release-20261025/stage2/source/`，不放进模型目录。

---

## 8. 阶段 1A：v2 定位收尾 + 代码开发 + 功能验收（出镜像前，挂载源码）

阶段 1A 有三条并行的线：**8.1 v2 定位收尾**、**第 3–7 节的代码开发**、**8.3 功能验收**。三条都完成后才出镜像（8.4）。

**机器**：gpu10 / gpu4 / gpu6（各 4×A100-40G）。一台机器同时只跑一个服务，三条线错开使用机器。

**输出根目录**：`/nfs-output/vdn-h3/release-20261025/`，按 `stage1a/`、`stage1b/`、`stage2/`、`stage3/` 分子目录。每个产物目录写 `README.probe`，内容包括完整启动命令、镜像、挂载源码的 commit 和请求 JSON。

起服务时复制 `/tmp/serve_split.sh` 为 `/tmp/serve_split_ab.sh` 再改（**不改原脚本**），让它能传入额外环境变量和 `--additional-config`。其余 VDN 环境变量（`ALLOW_UNTRAINED_TASKS`、`KV_GATHER_BUDGET_MB=192`、`expandable_segments`）保持 `VDN=1` 时的原样。

### 8.1 Singularity v2 定位收尾

背景和工具见 `docs/MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md`（下称"定位文档"）与 `docs/MiniMax-H3-Singularity-v2-修复后续-交接-2026-10-24.md`（下称"10-24 交接"）。这里要回答一个问题：**修复版 v2 的生产制品还有没有构造错误，"偏暗"到底是 v2 自身的风格还是我们的问题。**

| 编号 | 任务 | 做法 | 通过标准 |
|---|---|---|---|
| V1 | 补建 ref2va 形态目录（= 10-24 交接 T1） | 照 T1 做 `MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8-ref2va` | T1 的三条验收：`model_index.json` diff 为空；分片 inode 与 fl2va 形态相同；能用 ref2va 配置起服务 |
| V2 | 逐 block 调制核对 | 用定位文档 §3.8 的方法（`h3_modcheck.py` 目前只在本机 `/tmp` 下，要先拷到 GPU 机器，改顶部的 `UNP` 路径，用 `H3_PRUNED` 指定被测目录），核对 `-fixbias` 的 50 个 block 和 `final_layer` | 每层误差都在定位文档记录的正确层水平（约 1e-3），没有 0.6–0.7 倍幅度的层 |
| V2b | 制品链上的 fp32 缓冲 | 逐张量比较 `folded_bias`、`time_embedder.table`、`adaln_basis`、`adaln_mean`：① `-fixbias-VDN` 对 `-fixbias`：`folded_bias` 的差必须**等于** `curve-v2` 适配器的 `diff_b` 之和，其余缓冲逐位相同；② `-fixbias-VDN-INT8` 对 `-fixbias-VDN`：全部逐位相同（量化器不能动 fp32 缓冲） | 两条都成立 |
| V3 | VDN 曲线投影是否对得上 | 从 `stage-dmd-step-250-curve-v2` 的生成记录（README.probe 或命令历史）找出当时的 `--pruned`，比较它和 `-fixbias` 的 `time_embedder.table` | 逐位相同。理论上应该相同，因为那个 bug 只影响 `folded_bias`，不影响曲线表；不同就停下报告，需要重新投影 |
| V4 | "偏暗"是不是 v2 的风格 | 官方 diffusers oracle（`lightx2v:arm64-a100-latest` 镜像，v2 转换权重在 `/nfs-output/h3_diffusers_oracle/v2/`）对比我方**基础链路**（`-fixbias` BF16，FLASH_ATTN，无 VDN、无 INT8）。步数、seed、分辨率与 oracle 相同，跑 t2va s1、s5、s7 和 fl2va 雪地图各一条 | 每条亮度和运动与 oracle 的差 ≤ 5%（定位文档里 s5 是 35.7 对 36.1）。超出就用 `tools/minimax_h3_parity/` 找第一个发散点。**oracle 如果要加载 62 GB，先问负责人**（第 2 节第 5 条） |
| V5 | 图像条件复测（= 10-24 交接 T2，只做功能层面） | 按 T2 的用例和对照（v1.3 vs v2 修复版，fl2va 雪地图、S1，ref2va 浪人，5 s / 10 s） | 没有竖条纹、近黑、格子花屏；vmetrics 在正常范围；截帧齐全。**画质优劣留到阶段 1B 盲评** |
| V6 | 文档与提交（= 10-24 交接 T4、T5） | T4 更正旧文档；T5 提交剪枝工具修复和回归测试（**需负责人同意**），让修复随镜像一起发出 | 按 T4、T5 的验收 |
| V7（可选） | 10-24 交接 T6、T7 | T6 先和负责人对设计；T7 要加载 44 GB，**需同意** | — |

**V2–V4 如果牵出 serving 代码问题**：在阶段 1A 内修复并补测，绝不带进镜像之后再修。

### 8.2 代码开发

按第 3–7 节完成 P2 → P3 → P1 → F2 → F1 工具，单测全绿，各自 commit。F1 按 6.2 前置核验 → 6.5 在 v2 修复版上出一份制品（供 8.3 组 B 用）。

### 8.3 功能验收（只验"能正确开关、默认不变"，不评画质）

**通用数据**：每条片子都要有 md5、`bash /tmp/vmetrics.sh` 的亮度 Y 和运动量，以及 25% / 50% / 75% 截帧。

**组 A：P1**（v1.3 现网制品，同一实例，加 `VLLM_OMNI_VDN_TEXT_STATE_AB=1`）

| 档 | 模型 | `--lora-path` | 部署档 |
|---|---|---|---|
| fl2va / t2va | `/nfs-data/models/MiniMax-H3-Singularity-VDN-INT8` | `.../VDN-MiniMax-H3/stage-dmd-step-250-curve-fl2va-baked2` | `deploy-configs/minimax_h3_singularity_vdn8_fl2va_a100_40g.yaml` |
| ref2va | `/nfs-data/models/MiniMax-H3-Singularity-VDN-INT8-ref2va`（先 `ls -la` 确认是可用的链接目录） | 同上 | `deploy-configs/minimax_h3_singularity_vdn8_ref2va_a100_40g.yaml` |

用例：t2va s1；fl2va 雪地图 5 s；ref2va 浪人 5 s。每条依次发 `prompt`、`prompt`、`encoder`。

- A1：两次 `prompt` 的 md5 相同（实例内确定性）。不相同就停，后面的比较全部无效。
- A2：t2va 上 `encoder` 与 `prompt` 的 md5 **相同**。
- A3：fl2va / ref2va 上两者 md5 **不同**，且日志里 `rows` 不同。
- A4：无崩溃、无 OOM；显存峰值上涨 ≤ 0.5 GiB。
- 不带 AB 环境变量时请求带 `vdn_text_state_rows` → 400。

**组 B：F1**（v2 修复版底座：基线 `-fixbias-VDN-INT8`，对照 `-fixbias-VDN-VBVR-INT8`，两个实例依次起，`--lora-path` 都是 `curve-v2-baked`）

- B1：VBVR 实例启动日志里是 `0 adapters`；`config.json` 里 `comfy_lora_baked` 和 `vdn_baked_adapters` 两个 stamp 都在。
- B2：每个实例内，同一用例发两次 md5 相同。
- B3：显存峰值、单条耗时与基线差 ≤ 3%。
- B4：`‖ΔW‖/‖W‖` 分位数和 `ignored_layers` 对比结果写进报告。
- 用例：fl2va 雪地图 5 s、t2va s1 各一条，能正常出片即可。

**组 C：F2**（基线制品 + `--additional-config '{"semantic_bridge_path": "/nfs-data/models/MiniMax-H3-Semantic-Bridge/MiniMaxH3_SemanticBridge_v1.safetensors"}'`，默认 alpha 0）

fl2va 雪地图 5 s，依次发：不带字段、`alpha=0`、`alpha=0.10`。

- C1："不带字段"与 `alpha=0` 的 md5 相同。
- C2：`alpha=0.10` 的 md5 不同，日志里有 `Semantic Bridge applied`。
- C2b：t2va s1 也发"不带字段"和 `alpha=0.10` 两次：前者与 `alpha=0` 逐位相同，后者 md5 不同且有 `Semantic Bridge applied task=t2va`。
- C3：拒绝路径各打一次，都返回 400：`alpha=1.5`；mode=`foo`；续写模式加 bridge。ref2va 侧的拒绝在组 D 验。
- C4：用临时 debug 日志确认 4 个 rank 桥接后 `text_embeddings` 的 `float().sum()` 和 `abs().max()` 完全一致；验完删掉日志。
- C5：显存和耗时与不开 bridge 相比差 ≤ 1%。
- C7（建议做）：用 `tools/minimax_h3_parity/` 把一条 fl2va 请求的 prompt_embeds 和官方 diffusers oracle 对比，给出 cosine / max_rel；同时记下现网文本编码器是 BF16 还是 INT8。Bridge 是在 ComfyUI 的条件上蒸馏的，这一步确认我方条件和官方是同一个东西。

**组 D：ref2va 回归、组合、错配**

1. ref2va 实例用 v1.3 ref2va 现网配置，**不加任何新环境变量和新 additional-config**：
   - 启动日志里 VDN 相关行与改动前一致，并且有 `VDN text-state rows: default=prompt, per-request override disabled`；
   - 浪人 5 s 正常出片；
   - 请求带 `semantic_bridge_alpha` → 400。
2. 组合烟测：VBVR 制品 + bridge（`alpha=0.10`）+ `VLLM_OMNI_VDN_TEXT_STATE_ROWS=encoder` 同时开，跑 fl2va 一条：无报错、无 OOM、正常出片。
3. 错配防护：拿 ref2va 形态目录配 `semantic_bridge_path` 起服务 → 启动报错。

### 8.4 阶段 1A 出口条件（全部满足才出镜像）

- 第 3–7 节单测全绿，`-k "vdn or vdnh3"` 与基线相比不新增失败。
- V1–V5 通过（V6 中需要同意的提交已获同意）。
- 组 A–D 全部通过。
- 阶段 1A 报告（第 14.2 节）交负责人，负责人确认 commit 清单后出包。

---

## 9. 出唯一的新镜像，并原样替换现网

1. 按同步手册 §7 出包：GHA→ACR 直推，**新 tag**，不覆盖旧 tag，不并行推送同一个 tag。
2. **镜像烟测**（新镜像，不挂源码）：
   - fl2va 现网配置起服务，发雪地图一条；
   - ref2va 现网配置起服务，发浪人一条；
   - 两个实例的启动日志都要包含 `VDN text-state rows: default=prompt`；
   - 在镜像内对 `bake_comfy_lora.py --self-test` 跑一次。
3. **替换现网，配置不变**：先灰度 1 个副本，观察 24 h。错误率、p50 / p95 耗时、OOM 次数与旧镜像一致，再全量。新旧镜像跨启动，md5 不可比，这一步只看功能和指标。
4. 回滚：GPUStack 切回旧镜像 tag。

此后阶段 1B、2、3 **都用这个镜像，不再出包**。

---

## 10. 效果 A/B 通用方法（阶段 1B、2、3 共用）

### 10.1 用例集

- **回归集**（固定不变，每个阶段都跑，用来发现副作用）：
  - t2va s1、s5、s7（10 s）；
  - fl2va 雪地图、S1（5 s、10 s）；
  - 从线上 fl2va 请求里抽 4–6 条有代表性的（用内部素材，记录来源）；
  - ref2va 浪人（5 s、10 s）、多参考图 ≥3 张、带参考音频 1 条。**ref2va 部分只在阶段 1B 跑**，阶段 2、3 不动 ref2va 配置。
- **重点集**：每个阶段不同，专门覆盖该阶段特性**声称优化的场景**（第 11–13 节）。

### 10.2 生成参数

- 与现网一致：短边 768，8 步，现网部署档。
- 时长：重点集 5 s 全量，10 s 至少覆盖三分之一，15 s 选 2 条。
- 每条用例 2 个固定 seed：`42`、`2200`。

### 10.3 臂与实例

- **同实例臂**（P1、F2）：同一个服务内按臂交错发送。开始前先拿一条用例发两次基线，确认实例内确定性。
- **跨实例臂**（底座切换、VBVR）：同一台机器、同一镜像、同一部署档，时间上相邻依次起。每个实例内每条请求重复一次，验证确定性。完整记录两边的启动参数。

### 10.4 盲评

- agent 生成对比包：每条用例把两臂**随机**放左右，标成 X / Y。映射表单独存为 `mapping.json`，不给评审看。
- 评审表（CSV），每条用例填：
  - 偏好：X / Y / 持平；
  - 重点集的约束勾选清单：每条约束两边分别勾满足或不满足；
  - 红线维度各一项"是否明显更差"：首帧或身份保真、音画同步、伪影 / 花屏 / 闪烁、亮度异常。
- 由负责人或指定评审填写。**agent 不评优劣**，只客观描述差异。

### 10.5 客观数据

vmetrics 亮度和运动量、单条耗时、每步显存峰值。fl2va 的首帧 PSNR 只做健全性检查，不作为质量依据。

### 10.6 判定规则【待负责人确认，默认如下】

| 维度 | 通过条件 |
|---|---|
| 重点集 | 新臂在非持平的用例里被偏好 ≥ 60%，并且勾选清单满足率提升 ≥ 10 个百分点 |
| 回归集 | 红线维度"明显更差" 0 条；整体非持平偏好不低于 40% |
| 性能 | 耗时增加 ≤ 3%（F2 ≤ 1%）；显存峰值增加 ≤ 0.5 GiB；无新增报错 / OOM |

不通过 → 不切配置，把结论和数据归档。

### 10.7 切配置与灰度

通过后按第 0.2 节的方式改配置。先 1 个副本观察 24 h：错误率、p50 / p95 耗时、OOM 次数与切换前一致，再全量。回滚就是把配置改回去。

---

## 11. 阶段 1B：Singularity v2 上线 A/B + P1 A/B

### 11.1 v2 vs v1.3（跨实例）

| 臂 | fl2va 形态 | ref2va 形态 | `--lora-path` |
|---|---|---|---|
| v1.3（现网） | `MiniMax-H3-Singularity-VDN-INT8` | `MiniMax-H3-Singularity-VDN-INT8-ref2va` | `curve-fl2va-baked2` |
| v2 修复版 | `MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8` | V1 建的 `...-fixbias-VDN-INT8-ref2va` | `curve-v2-baked` |

两臂 P1 都是 `prompt`。**`--lora-path` 必须和底座配套**：v2 的曲线来自 Ref2VA 的时间嵌入，不能拿 `curve-fl2va-baked2`。

**重点集**（v2 相关、或 v2 声称改进的场景）：

1. **曾经崩坏的场景**：t2va s1、s5、s7（以前有竖条纹或近黑）。看亮度和运动量是否恢复、有没有残留条纹。
2. **亮度风格**：白天高亮、室内暖光、夜景各 2 条，用来判断 v2 偏暗能不能接受（10-24 交接 §5 指出这是要人看片决定的事）。
3. **图像条件的中后段一致性**：fl2va 雪地图、S1，再加 3 条线上抽样。
4. **ref2va 身份保真**：v2 的 block 0–24 来自 Ref2VA，可能有帮助。用例：浪人、多参考图 ≥3 张、带参考音频 1 条（看口型）。
5. **v2 发布页声称的改进**：agent 读 Singularity v2 的发布页（转换工具文档提到 `WarmBloodAban/Minimax-h3_Singularity`），每条声称至少转成 1 条用例；发布页没写的话就注明。

**决定**：生产底座。选 v2 → 两种形态的模型路径和 `--lora-path` 一起切，按 10.7 灰度。

### 11.2 P1：文本状态行 A/B（同实例，在 11.1 选定的底座上）

测试实例加 `VLLM_OMNI_VDN_TEXT_STATE_AB=1`，两臂是 `prompt` 和 `encoder`。

**重点集**：文本状态决定线性分支怎么理解条件，所以重点测"prompt 和图片内容耦合"的场景：

1. prompt 里显式指代 `<Picture 1>` 中的人物或物体，要求它做指定动作（fl2va，3 条）；
2. 长 prompt、多约束的 fl2va（3 条）；
3. 首尾双关键帧的 fl2va（2 条）；
4. ref2va 多参考图，prompt 分别指代每张参考图（3 条）；
5. ref2va 带参考音频（1 条）。

回归集：t2va 部分已由组 A 的 A2 证明两臂逐位相同，不用重复。

**决定**：P1 默认值。选 `encoder` → 现网设置 `VLLM_OMNI_VDN_TEXT_STATE_ROWS=encoder`，按 10.7 灰度。

---

## 12. 阶段 2：Semantic Bridge A/B（fl2va 部署形态：t2va + fl2va）

**基线** = 阶段 1B 定下的生产配置（底座 + P1 默认值）。fl2va 部署形态的测试实例配上 `semantic_bridge_path`，**同一实例**内按请求 alpha 分三臂：`0`（基线）、`0.10`、`0.15`，mode 都是 `per_token`。重点集分 t2va 和 fl2va 两半，两种任务都要测。

**重点集设计原则**：

- **t2va 半**：没有首帧，构图完全由条件决定，所以下表 9 类**全部**能测，静态约束（左右顺序、计数、文字、材质、镜面）和动态约束都算。作者的 prompt 本身就是文本条件，基本可以直接用。
- **fl2va 半**：静态构图主要由首帧决定，bridge 改变不了首帧里已有的东西，所以重点测**随时间变化的约束有没有被遵守或保持**。首帧要先满足静态约束（例如三件物体的左右顺序是对的），这样测出来的才是"保持"能力。

| # | 类别（对应作者声称的方向） | 示例约束 |
|---|---|---|
| 1 | 显式"不要做" / 保持静止 | 作者示例 02："右手平放在玻璃桌面上不动，五指分开可见" |
| 2 | 手与物体的对应 | 左手端杯、右手不动；换手 |
| 3 | 多物体左右顺序 | 运动和运镜中三件物体顺序不变 |
| 4 | 计数保持 | 整段视频里数量不多不少 |
| 5 | 文字 | 招牌或屏幕文字在运动中保持可读、不变形（作者示例中的 `NIGHT SHIFT`） |
| 6 | 材质与光照 | 玻璃透光、金属反射、陶瓷哑光在运动中保持正确 |
| 7 | 反射 / 透明 / 遮挡 | 镜中影像与实物动作对应 |
| 8 | 复杂动作序列 | 作者示例 01：追逐、翻越、落地的连续性 |
| 9 | 长 prompt 多约束 | 以上多条同时成立 |

- **prompt 来源**：作者的 `examples/01_rooftop_train_chase/prompt.txt`、`examples/02_glass_table_prompt_adherence/prompt.txt`，以及 `research/datasets/bridge_prompts_480.json`、`bridge_ood_prompts_160.json` 按类别抽样。**t2va 半**每类 3 条，约 27 条；**fl2va 半**每类 2 条，约 18 条，改写成 fl2va 格式（首行是 fl2va 的指令行，参照仓库技能 `h3-prompt-writing` 或官方写作指南）。原文和改写后的文本都存档。
- **fl2va 首帧来源**：内部已有素材，或用内部 Qwen-Image 服务按 prompt 描述的初始状态生成。记录来源和生成参数；不满足静态约束的首帧不要用。
- **勾选清单**：每条 prompt 列 3–6 条可观察的约束；作者 prompt 里已经写明的直接照搬。
- **回归集**：10.1 回归集里 fl2va 部署形态的部分（t2va 与 fl2va），再加音频听感检查（bridge 改的是条件，可能影响音频）。
- 判定（10.6）**按 t2va 和 fl2va 分开统计**。两种任务的结论可能不同，这时只能二选一：要么两种都开，要么都不开，或者靠网关只对其中一种请求下发 alpha。由负责人决定。
- 0.10 和 0.15 之间也按 10.6 的规则比较。

**决定**：是否开启；用服务端默认 alpha（写进 `semantic_bridge_default_alpha`，对 t2va 和 fl2va 同时生效），还是保持 0、只由网关按请求开（这样依赖网关透传字段）。按 10.7 灰度。

---

## 13. 阶段 3：VBVR A/B（fl2va 部署形态：t2va + fl2va）

**基线** = 阶段 2 定下的生产配置。如果 bridge 已开，**两臂都开同样的 bridge 配置**。

**制品**：在阶段 1B 选定的底座上烘焙（第 6.5 节）。如果和阶段 1A 功能验收用的底座相同，直接复用那份制品；不同就重新烘焙，并对新制品复做 8.3 组 B 的 B1–B4。

**臂**：基线制品 vs VBVR 制品（跨实例）。如果负责人在 D3 要求试 0.5 强度，加第三臂。

**重点集**（VBVR 声称：减少物体重复、减少穿模和互相穿插、改善角色动作逻辑、运动和交互中物体一致）：

| # | 类别 | 用例 |
|---|---|---|
| 1 | 官方验证集 | ModelScope 仓库 `validation/1..6/` 的 `001.png` + `prompt.txt` 直接作为 fl2va 用例。作者的 `original.mp4` / `VBVR.mp4` 只作参照，不进盲评 |
| 2 | 手-物交互 | 拿起、倒水、递给他人、开门 |
| 3 | 人-人交互 | 握手、拥抱、擦肩而过、传球 |
| 4 | 人-场景交互 | 坐下、靠桌、穿过门洞、上下楼梯 |
| 5 | 运镜下的多物体 | 桌面多件物品 + 环绕运镜、货架（容易出现重复） |
| 6 | 相似物体群 | 一排杯子、几只同色动物（看计数是否稳定） |
| 7 | 物理 / 因果 | 球弹跳、积木倒塌、物体堆叠 |

- **fl2va 半**：第 1 类 6 条全用；第 2–7 类每类至少 2 条，首帧来源同第 12 节。
- **t2va 半**：VBVR 烘进权重后 t2va 也会带上（已确认），所以第 2–7 类每类另写至少 2 条 t2va prompt。第 1 类的 `prompt.txt` 也各去掉首帧跑一次 t2va。
- 时长按 10.2，并且**一定要有 15 s 的用例**：VBVR 训练数据只有 5 帧短片，要看长片会不会退化。
- **勾选清单**：物体重复次数、穿模次数、动作逻辑错误、物体凭空出现或消失。
- **回归集**：10.1 回归集里 fl2va 部署形态的部分（t2va s1 / s5 / s7 与 fl2va 各条），再加音频听感（VBVR 只训练了视频）。
- 判定（10.6）**按 t2va 和 fl2va 分开统计**。VBVR 烘在权重里，没法只对一种任务生效：任何一种任务的回归集触发红线，都不能上线。

**决定**：是否上线。上线 → fl2va 部署形态实例的模型路径换成 VBVR 制品（`--lora-path` 不变），按 10.7 灰度。ref2va 实例不动。

---

## 14. 执行顺序与报告

### 14.1 执行顺序

1. **阶段 1A**（并行）：
   - 8.1 V1–V5（V6、V7 按需）；
   - P2 → P3 → P1 → F2 → F1 工具，每项写完单测、各自 commit；F1 前置核验 → 在 v2 修复版上出制品；文档 commit；
   - 8.3 组 A–D 功能验收；
   - 交阶段 1A 报告，等负责人确认 commit 清单和提交授权。
2. **第 9 节**：出唯一的新镜像 → 镜像烟测 → 原样替换现网并灰度。
3. **阶段 1B**：11.1 → 负责人决定底座 → 切配置并灰度 → 11.2 → 负责人决定 P1 → 切配置并灰度。
4. **阶段 2**：第 12 节 → 负责人决定 → 切配置并灰度。
5. **阶段 3**：第 13 节（需要时重新烘焙）→ 负责人决定 → 切配置并灰度。

**每个阶段都要等上一阶段的配置稳定（灰度 24 h 通过）后才开始**，下一阶段的基线就是上一阶段的生产配置。

### 14.2 阶段 1A 报告模板

```text
## 提交
- <hash> P2 / P3 / P1 / F2 / F1 tool / docs / (V6) prune fix

## 单测
命令（含容器与挂载）；N passed / M failed；失败用例逐条对照既存失败清单（新增 0）

## v2 定位收尾
- V1 ref2va 形态目录：三条验收结果
- V2 / V2b 调制与 fp32 缓冲核对：表
- V3 曲线表比对：结论
- V4 oracle 对照：s1 / s5 / s7 / fl2va 亮度与运动表；如有发散，给出第一个发散点
- V5 图像条件复测：表 + 截帧路径

## F1 前置核验与制品
- ComfyUI 源码中 qkv 切分 / fc1 顺序：<文件:行号 + 结论>；数值核验做了没有、结果
- 烘焙与量化命令、耗时；ΔW/W 分位数；ignored_layers diff；stamp 片段

## 功能验收
- 组 A–D 逐条结果（附日志片段）

## 待负责人确认
- 判定阈值（10.6）
- D3 VBVR 强度
- 外部依赖：网关透传 semantic_bridge_alpha / semantic_bridge_magnitude_match
## 偏离本文的地方（没有则写"无"）
```

### 14.3 阶段 1B / 2 / 3 报告模板

```text
## 阶段 <1B-底座 | 1B-P1 | 2 | 3>
- 镜像 tag；机器；两臂（或三臂）的完整启动参数
- 实例内确定性检查结果
- 用例清单（重点集 / 回归集，含 prompt 原文、首帧来源、seed、时长）
- 客观数据表：vmetrics、耗时、显存峰值
- 盲评包路径（mapping.json 单独存放的位置）、评审表模板路径
- 客观差异描述（不下优劣结论）
- 待负责人决定：<是否切配置 / 默认值>
```

---

## 15. 速查：涉及的文件、行号与路径（2026-10-25 HEAD，开工前先核对）

| 文件 / 路径 | 位置 | 用途 |
|---|---|---|
| `vllm_omni/diffusion/models/minimax_h3/denoise_loop.py` | 39–65 `_prompt_rows`；183 `text_len`；268–271 写入 `vdn_text_span` | P1 |
| `vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py` | ~1895 上游认领；~1916 我方认领；~1941 `validate_hybrid_runtime`；~2069 `latent_upscaler` 加载（F2 照抄配置读取）；~2244 `_adaln_sidecar_candidate`（F2 不注册子模块的先例）；3143 `_build_denoise_inputs`；3326–3328 tags 覆盖与 branch 构造；3471 `diffuse`；4248 `_prepare_request_inputs`；4381 `_prepare_encoder_conditioning_inputs`；~4507 `sampler` 解析；~4590–4627 context（含 `text_embeddings`）；4713 `_denoise_kwargs`；~4916 step 模式 | P1 / P2 / F2 |
| `vllm_omni/diffusion/models/minimax_h3/latent_upscaler.py` | 530–560 | F2 配置读取的参照 |
| `vllm_omni/diffusion/models/minimax_h3/vdn_hybrid.py` | 169–214 `readout`；233+ `_local_text_rows` | P1（只读） |
| `vllm_omni/diffusion/models/minimax_h3/vdn.py` | 766–797 `resolve_vdn_checkpoint` | P2 |
| `vllm_omni/diffusion/models/minimax_h3/fasth3.py` | 141–158 `_resolve_dit_attention_backend` | P2 |
| `vllm_omni/diffusion/models/minimax_h3/vdnh3.py` | 219–245 `from_od_config`；566–569 上游 text state | 参照 |
| `vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py` | 580–590 `__init__`；626–653 `enable_vdn_branch`；655–667 `enable_vdn`；873–974 forward 分派 | P3 |
| `tools/minimax_h3/bake_vdn_adapters.py` | 全文 | F1 工具结构参照 |
| `tools/minimax_h3/convert_comfy_convrot_to_partition.py` | 27–29；114–118 `plain_to_grouped` | F1（导入复用；工作树里有别人的未提交改动，**只读不改**） |
| `tools/minimax_h3/verify_partition_against_comfy.py` | 全文 | F1 前置数值核验参照 |
| `tools/minimax_h3/prune_partition_to_curve.py`、`tests/tools/test_prune_partition_to_curve.py` | — | V6（10-24 的修复，待提交） |
| `vllm_omni/quantization/tools/quantize_minimax_h3_int8.py` | — | F1 量化 |
| `tools/minimax_h3_parity/` | `dump_official.py` / `dump_vllm.py` / `compare.py` | V4、C7 |
| 测试文件 | `test_minimax_h3_vdn_prompt_rows.py`（P1）、`test_minimax_h3_vdn_isolation.py`（P2）、`test_minimax_h3_vdn_wiring.py`（P3）、`tests/tools/test_bake_comfy_lora.py`（F1，新）、`test_minimax_h3_semantic_bridge.py`（F2，新） | — |
| `docs/MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md` | §3.2 血统；§3.8 逐 block 核对 | V2、阶段 3 风险 |
| `docs/MiniMax-H3-Singularity-v2-修复后续-交接-2026-10-24.md` | §2 环境与脚本；§3 安全规则；§4 T1–T7；§5 待决事项 | 阶段 1A |
| 制品（现网 v1.3） | `MiniMax-H3-Singularity-VDN-INT8`（+`-ref2va`），`--lora-path curve-fl2va-baked2` | 基线 |
| 制品（v2 修复版） | `MiniMax-H3-Singularity-v2-pruned-r8-fixbias{,-VDN,-VDN-INT8}`，`--lora-path curve-v2-baked` | 阶段 1A / 1B / 3 |
| 新制品 | `...-fixbias-VDN-VBVR{,-INT8}`；`/nfs-data/models/MiniMax-H3-Semantic-Bridge/`；`/nfs-data/models/Minimax-H3-VBVR/` | F1 / F2 |
| `recipes/MiniMaxAI/MiniMax-H3-VDN.md`、`docs/vLLM-Omni上游同步操作手册-2026-10-12.md` | — | 文档登记 |

