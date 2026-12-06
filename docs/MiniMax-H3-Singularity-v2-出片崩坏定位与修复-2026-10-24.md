# MiniMax-H3 Singularity v2 出片崩坏：定位过程与修复 — 2026-10-24

本文记录 v2 在 vLLM-Omni 上"变暗 / 竖条纹 / 格子花屏"一事从现象到根因的完整过程，
重点是**怎么一步步排除、每一步用了什么证据**，供以后遇到"换了一份权重就出片崩坏"这类问题时参考。

相关文档：
- [v1.3 与 v2 对比（10-23）](MiniMax-H3-Singularity-v13-vs-v2-对比-2026-10-23.md)：其中第三、四节的结论已被本文推翻，见第 6 节。
- [v2 未剪枝接入（10-22）](MiniMax-H3-Singularity-v2-未剪枝接入-2026-10-22.md)

---

## 1. 结论先行

**根因**：`tools/minimax_h3/prune_partition_to_curve.py` 在折叠 AdaLN 偏置时，只有偏置和权重恰好落在
**同一个源分片**里才读偏置，否则用全零代替。`read_adaln_biases()` 已经把所有分片的偏置读进字典，
后面却没用；工具自带的自检也用同一个全零偏置算参考值，所以检查通过、什么都不报。

v2 未剪枝分区里恰好有 **16 个 block** 的权重和偏置分在不同分片：

```
2, 5, 8, 11, 14, 17, 22, 25, 28, 30, 33, 36, 39, 41, 44, 47
```

这 16 个 block 的 `folded_bias` 少了 `b`，调制幅度只剩正确值的 **0.62–0.70 倍**。其余 34 个 block
和 `final_layer` 正确（误差约 1e-3）。

**不是**：v2 权重本身、ComfyUI ConvRot 转换、VDN、INT8、torch.compile、注意力内核、TP 分片、
推理契约 / RNG、sigma shift、fp32 张量存成 BF16、适配器重复叠加。这些都逐一排除过（见第 3 节）。

**修复**：偏置改从全部分片的字典里取，找不到直接报错；补回归测试；在修好的基座上重做剪枝 → VDN
烘焙 → INT8 量化。修复后基础链路与官方 Diffusers 实现一致（s5 亮度 35.7 对 36.1），生产链路
八场景全部恢复为连贯画面。

---

## 2. 现象与最初的误判

**现象**（剪枝 + VDN 8 步 + INT8，10 s t2va，seed 2200）：八个场景全部退化，运动量减半，
亮度掉到 v1.3 的 1/2~1/3，s1/s5 出现竖条纹，s7 近黑。

**最初的判断**（10-23 文档）及其问题：

| 当时的说法 | 问题 |
| --- | --- |
| 制品层面两条链路"对等"，烘焙没有可查的错误 | 只比了张量名、形状、dtype 和烘焙增量，**没比剪枝后调制的数值**。结构相同不等于数值正确 |
| v2 改了时间嵌入（`proj_out` 变 6%） | 实际上 v2 的时间嵌入就是官方 Ref2VA 的，6% 是 Ref2VA 与 FL2VA 的原有差异（见 3.2） |
| 图像条件任务可用，纯文 t2va 不能用 | t2va 全是 10 s、图像条件全是 5 s，两个因素混在一起；雪地 fl2va 的指标是首帧相关，而 fl2va 本来就钉住首帧 |
| "v2 未剪枝 + 20 步"也近黑 | 那条的制品和注意力配置没记录，不能当对照 |

**教训**：静态检查（名字、形状、增量范数）只能证明"没有结构错误"，不能证明数值正确。
凡是工具自己算参考值、自己检查自己的地方，都要怀疑参考值是否和被测值共享了同一个错误输入。

---

## 3. 定位过程

整体思路：**先证明权重没问题 → 找一个独立实现做基准 → 在我们的链路里逐个去掉变量 → 用权重替换
二分到具体张量组 → 用逐层激活对照定位到具体算子 → 回到制品逐 block 核对数值**。

### 3.1 转换是否正确：全量独立复算

原先的 `verify_partition_against_comfy.py` 只抽查了 3 个 block 的 QKV（组大小 256），组 64 的
AdaLN 层在真实检查点上从未独立复算过。这次写了独立脚本，对 ComfyUI 文件的每个量化层按自己的
`.comfy_quant` 读组大小，自己反量化、自己做 Hadamard 逆变换、自己做 QKV 按头重排，再和分区比：

- 量化层：`int8_tensorwise` 组 64 共 50 层、组 256 共 200 层（"65/250"的说法是错的），
  全部 relL2 ≤ **1.666e-3**（就是 int8 量化噪声）。
- 非量化张量 285 个全部一致；`token_refiner` 的 QKV 经重排后误差为 0。
- 没有缺失或多余的键。

**结论：转换正确。**

### 3.2 v2 到底是什么：逐张量回归到官方基座

对 v2 每个张量，拟合 `W - FL = a·(Ref - FL) + r`（a=1 表示来自 Ref2VA，a=0 表示来自 FL2VA，
r 是额外的微调残差）：

| 部位 | 来源 | 微调残差 |
| --- | --- | --- |
| block 0–24 的 qkv/out/fc1/fc2 | Ref2VA | 1.3–2.2% |
| block 25–49 的 qkv/out/fc1/fc2 | **FL2VA** | 1.3–2.2% |
| 50 个 `adaln_proj` 权重 | Ref2VA | 约 0.87% |
| `token_refiner` 投影 | Ref2VA | 1–2% |
| `time_embedder`、所有偏置、norm、`final_layer` 等 | Ref2VA | 0（仅 BF16 舍入） |

这和作者 HF 卡片上的 "fusion of `ref`, `fl`, and `b25-49`" 吻合。v1.3 则全部是 FL2VA 来源。
所以 v2 和 v1.3 的时间嵌入差 6%，只是 Ref2VA 和 FL2VA 本来就不同。

### 3.3 vLLM 上的官方权重对照：先确认链路本身没坏

同一套 VDN 8 步 INT8 链路，10 s t2va，亮度（s1 / s5 / s7）：

| 制品 | s1 | s5 | s7 |
| --- | --- | --- | --- |
| 官方 FL2VA | 110.3 | 74.8 | 45.4 |
| 官方 Ref2VA（换 fl2va 的 model_index） | 85.2 | 60.7 | 47.9 |
| 官方 Ref2VA 0–24 + FL2VA 25–49（与 v2 同结构，无微调残差） | 83.9 | 67.2 | 60.8 |
| v1.3 | 88.2 | 68.3 | 40.4 |
| v2（旧制品） | 18.2 | 21.1 | 6.8 |

**结论**：链路处理官方权重正常；"Ref 与 FL 拼接"这个结构本身也不会让画面崩坏。

### 3.4 独立实现做基准：官方 Diffusers oracle

用官方 Diffusers `MiniMaxH3ModularPipeline`（lightx2v 镜像，diffusers 0.40.0）跑同一份转换后的
v2 权重。条件：t2va，无 LoRA、无 VDN，BF16，20 步，5 s，1344×768，seed 2200。

| | 亮度 / 运动 | 画面 |
| --- | --- | --- |
| oracle 跑官方 FL2VA，s5 | 51.2 / 100.0 | 正常 |
| oracle 跑 v2，s5 | **36.1 / 183.2** | **正常**，比 FL2VA 暗约三成，属于风格 |
| oracle 跑官方 FL2VA，s7 | 41.0 / 36.8 | 正常 |

**结论**：v2 权重本身能出正常画面，问题在我们这边。v2 比 FL2VA 偏暗是它固有的风格，不是 bug。

### 3.5 在 vLLM 里逐个去掉变量

以下全部为 v2，s5 / s7，5 s，20 步（除注明外）：

| 臂 | 配置 | s5 亮度 / 运动 | s7 亮度 / 运动 |
| --- | --- | --- | --- |
| A | 剪枝 BF16，FLASH_ATTN，**无 VDN、无 INT8** | 7.5 / 23.0（格子花屏） | 14.8 / 84.7 |
| B | 剪枝 BF16 + VDN 8 步（无 INT8） | 24.6 / 251.5 | 6.3 / 25.2 |
| C1 | 同 A，**关 torch.compile**（`enforce_eager` + granularity `none`） | 6.5 / 20.4 | 14.8 / 88.3 |
| C2 | 同 A，**注意力换 TORCH_SDPA** | 7.1 / 28.6 | 15.6 / 90.4 |

**结论**：VDN、INT8、编译、注意力内核都不是原因。臂 A 与 oracle 条件几乎一样，差在 vLLM 实现
和"剪枝"这一个变量上（oracle 用的是未剪枝权重）。

另外排除：
- **sigma shift**：v2 和官方分区的 `model_index.json` 都是视频 12.0、音频 3.0，和 oracle 调度器一致。
- **CFG**：H3 检查点是 guidance 蒸馏的，两边都没有负向分支。
- **适配器重复叠加**：`*-baked` 目录里只有 `linear_branch`，没有 `adapters/`。

### 3.6 权重组替换二分：找到触发的张量组

在臂 A 的配置下，把 v2 剪枝分区里的某一组张量换回官方值（工具：自写的 `h3_override.py`，要求
形状和 dtype 完全一致）：

| 探针 | 替换内容 | s5 亮度 / 运动 | s7 亮度 / 运动 |
| --- | --- | --- | --- |
| P1 | 200 个 block 投影换回官方（0–24 用 Ref2VA，25–49 用 FL2VA） | **32.8 / 85.8** | 19.9 / 99.8 |
| P2 | 只换 token_refiner 投影 | 19.3 / 57.8 | 12.9 / 67.9 |

触发源指向 block 投影。但我检查了这些权重的最大值、行列范数和最大奇异值，和官方都在 ±5% 以内，
没有离群值。"同一份权重 oracle 能跑、我们不能跑"，说明问题在**我们怎么用这些权重**。

> 事后看：P1 能恢复，是因为官方投影对"16 个 block 少了偏置"的容忍度更高，而 v2 的微调投影
> 叠加上残缺的调制就崩了。所以这一步指向的是"投影 × 调制"的组合，而不是投影本身有错。
> 二分找到的是**触发条件**，不一定就是**缺陷所在**。

### 3.7 逐层激活对照：定位到具体算子

做法：
1. vLLM 设 `VLLM_OMNI_H3_INFERENCE_CONTRACT=official_diffusers_v1`，让噪声与 oracle 完全一致
   （block 0 的输入相对误差 0.001，证明噪声和行顺序都对上了）。
2. vLLM 打补丁版 `minimax_h3_transformer.py`（用 `-v` 挂进容器，不改仓库），oracle 用 forward hook，
   两边用同一个记录器：每个 block 的输出乘以同一个固定随机投影矩阵 `R[H,16]`（seed 1234）后保存，
   按"第几次 forward"对齐比较。
3. 先跑官方 FL2VA 作为基准，再跑 v2。

第 0 步的结果（vLLM 对 oracle 的相对误差）：

```
FL2VA:  in 0.001  b0 0.014  b1 0.007  b2 0.008  b5 0.008  b10 0.008  b20 0.014  b30 0.034
v2:     in 0.001  b0 0.011  b1 0.006  b2 0.148  b5 0.204  b10 0.200  b20 0.321  b30 0.544
```

官方权重全程平稳，v2 **在 block 2 跳了 18 倍**并持续放大。

再拆开 block 2 内部：

```
b1 输出 0.0064 → b2.m1（norm1 后乘调制）0.843 → q/k/v 0.51–0.56 → attn 0.50 → ... → b2 0.148
```

上一个 block 的输出还对得上，"归一化后乘调制"这一步就差了 84%。问题在 **AdaLN 调制**上。
直接导出 block 2 的六张调制表比较：两边方向一致（余弦 0.98–0.999），vLLM 的幅度只有 oracle 的
**约 0.65 倍**。

### 3.8 回到制品：逐 block 核对调制

对 50 个 block 分别用三种方式计算调制：
- **精确值**：未剪枝 v2 的 `W @ silu(temb(t)) + b`
- **剪枝值**：剪枝制品里的 `W' @ c(t) + folded_bias`（vLLM 实际执行的）
- **重建值**：剪枝制品自带的 `adaln_basis`、`adaln_mean`、`table`，配未剪枝的 `W` 和 `b`

结果（t = 0 / 0.5 / 1 都一样）：

| | 剪枝值对精确值 | 重建值对精确值 | 剪枝值幅度 / 精确值幅度 |
| --- | --- | --- | --- |
| 16 个 block（2, 5, 8, …, 47） | 0.30–0.38 | 0.001 | 0.62–0.70 |
| 其余 34 个 block | 约 0.001 | 0.001 | 1.000 |

重建值是精确的，说明曲线拟合本身没问题（1025 点 relL2 中位 1.3e-5，最大 1.6e-4），错的只是
存下来的 `folded_bias`。再查 v2 未剪枝分区的分片索引：**权重和偏置分在不同分片的正好是这 16 个
block**，第一个就是 block 2，和激活分叉的位置吻合。读剪枝工具源码，确认了第 1 节所述的 bug。

---

## 4. 修复

### 4.1 代码

`tools/minimax_h3/prune_partition_to_curve.py`：

```python
# 修复前：偏置只在同一分片时才读，否则悄悄用零
bias = (
    handle.get_tensor(bias_key)
    if bias_key in names
    else torch.zeros(tensor.shape[0], dtype=torch.float32)
)

# 修复后：从所有分片收集的字典里取，找不到直接退出
if layer not in biases:
    raise SystemExit(f"{layer}.adaln_proj.linear.bias not found in any shard")
bias = biases[layer]
```

### 4.2 回归测试

`tests/tools/test_prune_partition_to_curve.py`：构造一个两分片的小分区，时间曲线恰好是 rank-8
可表示的，里面放两个 AdaLN 层，一个权重和偏置同分片，一个跨分片（偏置非零）。断言两层的
`folded_bias == W @ mean + b`（相对误差 < 1e-5），且输出里不残留 `.adaln_proj.linear.bias`。

- 用旧逻辑跑：在跨分片的 `blocks.2` 上失败。
- 用修复后的工具跑：通过。

### 4.3 重建制品

均为新目录，旧目录未动：

```
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias            剪枝 BF16（工具报 worst modulation rel 1.674e-4）
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN        bake_vdn_adapters，VDN = stage-dmd-step-250-curve-v2
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8-fixbias-VDN-INT8   quantize_minimax_h3_int8，weight_only，19.5 GiB
```

curve-v2 的 VDN 投影只依赖 `time_embedder.table` 和完整曲线，不涉及 `folded_bias`，可直接复用，
不用重新投影。用 3.8 节的脚本复核新制品：50 个 block 最大误差 1.7e-3，没有任何 block 超过 0.01。

### 4.4 修复后的效果

**基础链路**（剪枝 BF16，20 步，5 s）：

| | s5 亮度 / 运动 | s7 亮度 / 运动 |
| --- | --- | --- |
| 修复前 | 7.5 / 23.0（格子花屏） | 14.8 / 84.7 |
| **修复后** | **35.7 / 182.9** | 22.4 / 28.8 |
| oracle-v2 | 36.1 / 183.2 | — |

**生产链路**（剪枝 + VDN 8 步 + INT8，10 s t2va，亮度）：

| | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1.3 | 88.2 | 74.6 | 121.7 | 100.1 | 68.3 | 82.7 | 40.4 | 111.2 |
| v2 旧制品 | 18.2 | 49.6 | 94.9 | 27.8 | 21.1 | 67.5 | 6.8 | 69.2 |
| **v2 修复后** | 25.3 | 61.4 | 111.5 | 65.8 | 40.2 | 83.1 | 19.0 | 73.6 |

八个场景全部改善，格子和竖条纹消失，画面连贯。整体仍比 v1.3 暗，和 oracle 下 v2 比 FL2VA 暗约
三成一致，是 v2 的风格。

---

## 5. 受影响的制品

以下都由有 bug 的剪枝工具产出，**应停用**：

```
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-r8
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-VDN
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-VDN-INT8
/nfs-data/models/MiniMax-H3-Singularity-v2-pruned-VDN-INT8-ref2va
```

不受影响或未确认：
- v1.3 的剪枝制品：ComfyUI 发布文件里自带曲线表，是上游剪好的，不经过这个工具。
- 官方 FL2VA / Ref2VA 的剪枝制品：在线上一直正常出片，但这次没有逐个确认它们是否由这个工具产出。
  有疑问时，用 3.8 节的方法逐 block 核对一遍即可。
- v2 未剪枝制品（`v2-partition`、`v2-VDN`、`v2-VDN-INT8`）：不经过剪枝。不过 v2 未剪枝 VDN 的
  出片之前也偏暗，这次没有在修复后的口径下重跑，原因未单独确认。

以后**任何**用 `prune_partition_to_curve.py` 产出的制品，都应确认是在修复之后生成的。

---

## 6. 被推翻的结论

10-23 对比文档中：
- "制品层面两者对等、没有可指认的构造错误"：错。16 个 block 的 `folded_bias` 缺偏置。
- "`proj_out` 变动 6% 是 v2 唯一需要特别处理的地方"：错。那是 Ref2VA 与 FL2VA 的原有差异。
- "图像条件任务可用、纯文 t2va 不能用"：错。崩坏和任务类型无关，和那 16 个 block 有关。

---

## 7. 经验与检查清单

**排查思路**
1. **先证明权重对**：转换后做**全量**独立复算，不要只抽样；抽样漏掉的往往正是另一类层
   （这次是组 64 的 AdaLN）。
2. **找一个独立实现做基准**：官方 Diffusers oracle 是最强的判别器，能直接区分"权重本身的问题"
   和"我们链路的问题"。基础设施在 `/nfs-data/models/MiniMax-H3-Diffusers-FL2VA-BF16/`
   （`scripts/` 下有转换和运行脚本）。
3. **控制变量要真的只差一个**：每条对照都记录制品路径、注意力后端、步数、时长、契约。记录不全
   的数据点，宁可不用。
4. **用权重替换二分**：比读代码快得多，但它找到的是触发条件；还要结合别的证据判断缺陷到底在哪。
5. **逐层激活对照**：用 `official_diffusers_v1` 契约让噪声一致，比较随机投影而不是保存全量张量；
   先拿官方权重跑一遍，确认基准误差有多大，再看可疑权重在哪一层跳变；跳变点再拆开到算子。
6. **按 block 看，别只看整体**：这次 34/50 个 block 是对的，任何平均或抽样指标都会稀释信号。

**工具编写**
- 自检的参考值必须独立于被测路径。这次自检和输出用了同一个零偏置，所以永远通过。
- "读不到就用默认值"在权重处理里几乎总是错的，应该直接报错。
- 分片是按张量切的，**同一层的权重和偏置可能在不同分片**。按分片流式处理时，跨张量的依赖
  必须先全局收集。
- 新工具要有覆盖"跨分片"场景的测试。

**环境注意**
- 62 GB BF16 或 44 GB 未剪枝 INT8 在 251 GB 内存的机器上用 TP4 加载，会把内存压垮，曾导致一台机器
  宕机。加载期间要盯 `/proc/pressure/memory`：full avg10 连续超过 50 就应停掉。38 GB 剪枝 BF16 可以
  正常加载。
- 远程 `pkill -f <pattern>` 会匹配到 ssh 自己的命令行把会话杀掉，模式里要写成 `[w]ait_run.sh` 这种形式。

---

## 8. 产物与脚本

**出片**（在 GPU 机器的 NFS 上）：

```
/nfs-output/vdn-h3/scenario-v2/v2_fixbias/s{1..8}.mp4                  修复后，生产链路
/nfs-output/vdn-h3/scenario-v2/probe_split/A_fixbias/{s5,s7}.mp4       修复后，基础链路
/nfs-output/vdn-h3/scenario-v2/oracle/{v2,fl2va}/                      官方 Diffusers 基准
/nfs-output/vdn-h3/scenario-v2/probe_split/{A_*,B_*,C1_*,C2_*,P1_*,P2_*}/  各对照臂
/nfs-output/vdn-h3/scenario-v2/actdump/、actdump2/                     逐层激活导出
```

每个目录下都有 `README.probe`，记录了完整命令和配置。

**探针制品**（可随时删除）：`/nfs-data/models/_probe-*`，各自带 `README.probe`。

**一次性分析脚本**（放在 GPU 机器的 `/tmp` 下，未入库）：

| 脚本 | 用途 |
| --- | --- |
| `h3_verify_all.py` | ComfyUI 文件对分区的全量独立复算 |
| `h3_lineage.py` | 逐张量回归到 Ref2VA / FL2VA 基座 |
| `h3_wstats.py` | 投影权重的幅度和奇异值异常检查 |
| `h3_override.py` | 按正则把一组张量替换成另一份分区的值 |
| `h3_actdump.py` / `h3_actcmp.py` | 逐层激活记录与对比 |
| `h3_modcheck.py` | 逐 block 核对剪枝调制（精确值 / 剪枝值 / 重建值） |

如果以后要复用，建议把 `h3_modcheck.py` 的逻辑并入剪枝工具的出厂检查，或单独放进 `tools/minimax_h3/`。
