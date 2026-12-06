# MiniMax-H3 Singularity v2（未剪枝）接入 — 2026-10-22

> **勘误（2026-10-24）**：本文第三节关于 v2 出片崩坏的部分结论已被推翻。
> 根因是剪枝工具在权重与偏置分处不同分片时丢了 AdaLN 偏置（v2 有 16 个 block 中招），
> 与 v2 权重、VDN、INT8、注意力实现均无关。修复与完整定位过程见
> [v2 出片崩坏定位与修复](MiniMax-H3-Singularity-v2-出片崩坏定位与修复-2026-10-24.md)。
> 文中"v2 改了时间嵌入""图像条件可用、纯文不能用"等表述请以该文第 6 节为准。


社区把 `WarmBloodAban/Minimax-h3_Singularity` 更新到 **v2**（2026-10-21 上传
`Minimax-h3_Singularity_ref2va_v2_int8.safetensors`，34,004,507,622 B）。本文记录它到底是什么、
我们这条链路能不能直接用、改了什么、以及核验结果。

结论先给：**引擎不需要新能力，缺的是「未剪枝 ComfyUI → 分区」这一种转换**；补上之后 v2 已经
走完整条链路（转换 → 烘 VDN → INT8 → 起服务 → 出片），并与现网 v1.3 做了同参数 A/B。
过程中查出一个**旧工具里一直存在、只是被剪枝制品掩盖**的缺陷：ConvRot 的旋转组大小是**按层**
的，不是按发布的。

---

## 一、v2 是什么（读 header，不下 34 GB）

用 HTTP Range 读 safetensors 头部即可判定发布形态，无需下载权重：

| 文件 | 体积 | tensors | 量化层 | `adaln_t_table` |
| --- | --- | --- | --- | --- |
| `ref2va_v1.3_int8` | 34.0 GB | 1035 | 250 | 无 |
| **`ref2va_v2_int8`（新）** | 34.0 GB | **1035** | 250 | **无** |
| `ref2va_Pruned_v1.3_int8`（现网来源） | 21.0 GB | 932 | 200 | 有 `[1025, 8]` |

三条硬事实：

1. v2 与 v1.3_int8 的 **key / shape / dtype 逐个相同**（1035 个，零差异）——格式与架构没动；
2. `comfy_quant` 仍是 `int8_tensorwise` + `convrot`，但**组大小按层不同**（见第三节）；
3. v2 **没有曲线表** → 它是**未剪枝**版，与 `v1.3_int8` 同一发布类别，**不是**我们现网用的
   `Pruned` 那一支。

抽样 7 个 block 的 `qkv_proj.weight_scale` 与 v1.3 逐字节比：relL2 **1.4e-3 ~ 8.7e-3**，全部不等。
即 v2 是一次小幅度权重精修，量级比当初那次微调（1~3%）还小，但**确实换了权重**。

---

## 二、为什么不能直接喂现有工具

`tools/minimax_h3/convert_comfy_convrot_to_partition.py` 原本只认剪枝发布，第一道门就拒：

```python
if table_key not in keys:
    raise SystemExit(f"{src} has no {CURVE_SRC}; it is not a curve-pruned checkpoint")
```

它还有三个只对剪枝成立的假设：`--reference` 必须是曲线剪枝分区（要 `time_embedder.table` +
`adaln_basis/mean`，且曲线表逐位一致才借）、`adaln_proj.linear.bias` 要改名 `folded_bias`、
`time_embedder.proj_in/out` 不存在。未剪枝发布里这四条**一条都不成立**。

引擎侧没有障碍：`arch.adaln_rank is None` 就走原始路径，官方基座、Turbo8、VDN8 都是未剪枝。

---

## 三、改了什么（本仓）

`tools/minimax_h3/convert_comfy_convrot_to_partition.py`：

1. **`--unpruned`**（并支持自动识别：无曲线表但有 `time_embedder.proj_in.weight`）：
   跳过曲线表与借用、保留 `adaln_proj.linear.bias` 原名、不要求参考分区是剪枝的；
2. **`--check-reference`**：`--reference` 只提供 `config.json` 与兄弟组件，自检基线可以单独给
   一个权重干净的分区（这里用官方 `MiniMax-H3/FL2VA`）；
3. **按层读 ConvRot 组大小**（本文最重要的修复，见下）；
4. 产出的 `config.json` 会剥掉参考分区的 `quantization_config` 与 `vdn_baked_adapters`——
   输出是**生底模**，带着别人的量化声明或烘焙戳会让加载器认错；
5. 每 25 个张量打一行进度（此前全程无输出，25 分钟的转换像个死进程）。

### 按层的 ConvRot 组大小

v2 的 250 个量化层里：

| 层 | 层数 | in_features | convrot_groupsize |
| --- | --- | --- | --- |
| `blocks.N.attn/mlp.*` | 200 | 5376 / 7168 / 14336 | **256** |
| `blocks.N.adaln_proj.linear` | 50 | 2688 | **64**（2688 不能被 256 整除） |

旧代码取**第一个** `comfy_quant` blob 的组大小当全局值。剪枝发布里 200 个量化层全是 256、AdaLN
被重构成 rank 8 后根本不量化，所以这个假设一直**侥幸**正确。到 v2 上，排序第一的是
`blocks.0.adaln_proj.linear` → 取到 64 → 200 个大层被用错的 Hadamard 反旋转。

后果不是精度下降：自检当场报 **150 个张量与基座近正交（relL2 ≈ 1.0）**，正是这套自检存在的意义。
修法是每层读自己的 blob，再加一个按组大小缓存的 Hadamard 表。

---

## 四、链路（与现网 v1.3 完全同构，只换源）

```text
ModelScope 镜像 (sha256 db3ec5…，与 HF 一致)
  └─ convert --unpruned  → MiniMax-H3-Singularity-v2-partition        61.7 GiB BF16 / 535 tensors
      └─ bake_vdn_adapters (stage-dmd-step-250，未投影) → …-v2-VDN     61.7 GiB
          └─ quantize_minimax_h3_int8 --activation-scheme weight_only → …-v2-VDN-INT8   44 GB
              └─ 同一批 shard 硬链接出 …-v2-VDN-INT8-ref2va（model_index 声明 partition=ref2va）
```

与 v1.3 的关键差别：**未剪枝基座不需要把 turbo 投影到 8 维曲线**，直接烘 2688 维的原始 turbo；
`curve-fl2va` / `curve-ref2va` 那个「拿错不报错」的坑在未剪枝这条路上**整个不存在**。

两个部署形态仍是「一份权重 + 两份 `model_index.json`」：fl2va 声明
`partition=fl2va, tasks=[t2va, fl2va]`，ref2va 声明 `partition=ref2va, tasks=[ref2va]`；
shard 用硬链接，44 GB 只占一份。兄弟组件分别指向官方 `MiniMax-H3/Ref2VA` 与 `FL2VA`。

**实测范围**：ref2va 形态已起服务并出片（5.3/5.4）。fl2va 形态只落了目录（硬链接 + fl2va
`model_index.json`），**没有单独起服务验证**——它与 ref2va 共用同一批 shard，差别只有
`model_index` 里那三个字段，风险与现网 fl2va（同构、已在线 3 天）同级；真要上线前补一发
fl2va 出片即可。

---

## 五、核验

### 5.1 源与转换

| 项 | 结果 |
| --- | --- |
| 下载 sha256 | `db3ec568…b6f8a7f`，与 HF 的 `X-Linked-Etag` 一致 |
| 图层结构 | `65/250` 组 64、`200/250` 组 256，Hadamard 正交性 `‖HHᵀ−I‖ = 0.0` |
| 转换自检 | 156 个张量与官方 FL2VA 比较，**无近正交**；250 层反旋转、52 处 QKV 重分组 |
| 产出 | 535 tensors / 61.7 GiB，`_class_name=MiniMaxH3DiTModel`、`_singularity_pruned=false`、无 `adaln_rank`、无 `quantization_config`、无 `vdn_baked_adapters` |
| INT8 | `is_checkpoint_int8_serialized=true`、`activation_scheme=weight_only`、67 个 ignored 层（其中 51 个 `adaln_proj`） |

### 5.2 独立复算（不看转换器的自检，另写一套 numpy）

对 `blocks.{0,25,49}.attn.qkv_proj` 用**独立实现**的 Hadamard、独立实现的分头重排重新算一遍，
再与写入磁盘的分区张量比：

```text
block 0  group=256 relL2=1.657e-03  row-norm max|d|=2.054e-04  (as-stored relL2=1.404)
block 25 group=256 relL2=1.658e-03  row-norm max|d|=2.505e-04  (as-stored relL2=1.405)
block 49 group=256 relL2=1.652e-03  row-norm max|d|=1.083e-04  (as-stored relL2=1.407)
PASS: worst relL2 1.658e-03 (limit 5e-3)
```

两件事同时被证明：反旋转+重分组后的误差在 bf16 噪声级（1.6e-3）；**不重分组**时是 1.40
（≈√2）——说明那个变换确实发生了，不是"碰巧对上"。

### 5.2b 回归与工具

* `tests/tools/test_convert_comfy_convrot.py`：用两层的合成检查点（AdaLN 组 64、QKV 组 256）
  跑一遍转换，断言两条层都回到 2e-2 以内、QKV 逐头重排正确。**把「取第一个 blob」的旧写法
  注入回去，这条测试会失败**——它不是摆设。
* `tools/minimax_h3/verify_partition_against_comfy.py`：对任意一次转换做独立复算，
  即 5.2 用的那套 numpy 实现，可直接对别的制品复用。

### 5.3 起服务

`10.0.0.115:40100`（gpu34，4×A100-40G），`--deploy-config` 用现网 ref2va 那份，VDN 用
`stage-dmd-step-250-baked`（adapters 已摘，否则加载器会拒绝二次应用）。启动耗时 8~16 min
（44 GB 权重 + regional compile，取决于 NFS 冷热），`/health` 200。复现脚本留在
`gpu34:/tmp/serve_v2.sh`（`MODEL=…-ref2va bash /tmp/serve_v2.sh`）。

### 5.4 出片 A/B（同 prompt / 同参考图 / seed 2200 / 5 s / 1344×768 / 8 步）

| | 现网 v1.3（pruned + 曲线投影 turbo） | v2（unpruned + 原始 turbo） |
| --- | --- | --- |
| HTTP | 200 | 200 |
| 首条（冷启动后第一条） | 174 s | 347 s |
| 稳态 | **122 s** | **139 s** |
| 视频 | 1344×768 / 24 fps / 124 帧 / 5.175 s | 同 |
| 音轨 | 有 | 有 |
| 可复现性 | 两次请求 **sha256 相同** | 两次请求**像素相同**（mp4 容器字节有差异） |
| 亮度（frame 1.0 s / 4.5 s） | 52.7 / 69.3 | 31.7 / 30.7 |
| 锐度（Laplacian 均值） | 2.95 / 5.22 | 1.89 / 1.96 |

两条片子都**遵从提示词**（黑虚空中红衣浪人、绯红斩击弧、烟雾与飞散碎片），画面结构完整，
不是「加载成功但输出错模型」那种坏法；v2 明显更暗、更柔，同帧 `corr≈0.22`——换了权重本该
不同，但这个差距是否可接受，**本文给不出结论**（见下方口径说明）。

⚠️ 锐度是 **Laplacian 均值**，与团队评测的口径不同，只能做同一次 A/B 的相对比较，不能和
`Singularity评测-20260909` 里的 108.6 / 60.1 并列。

⚠️ 5 s 短档只证明链路通、内容对；**v2 的画质结论必须用 15 s 官方多镜头用例 + 团队指标重跑**，
本文的短档数字不足以支持「v2 更好/更差」。

### 5.5 fl2va 与 ref2va 的效果差异（同一份权重，两个 model_index）

四个变量只动一个：任务形态。权重是同一份 v2 pruned INT8（ref2va 目录是 hardlink），
seed 2200、5 s、8 步、1344×768、同一张输入图（雪地森林：熟睡的巨狼 + 披斗篷的小老鼠）。

- **用例 A（同场景）**：提示词描述的就是输入图里正在发生的事（小老鼠往前迈一步、雪雾、推镜）。
- **用例 B（换场景）**：提示词要求换成沙漠峡谷（同一角色、正午、红沙、跟拍）。

| 首帧 vs 输入图 | A_fl2va | A_ref2va | B_fl2va | B_ref2va |
| --- | --- | --- | --- | --- |
| PSNR (dB) | **23.04** | 19.55 | **24.49** | 8.31 |
| 相关系数 | 0.970 | 0.951 | **0.989** | **−0.225** |
| 首帧亮度 | 68.1 | 57.3 | 61.0 | 57.7 |

| 相邻秒画面差（\|Δ\| 均值，0.5→1.5→2.5→3.5→4.5 s） | 判读 |
| --- | --- |
| B_fl2va：**66.0** / 15.3 / 16.5 / 13.9 | 第 1 秒内发生**场景切换**（雪地→沙漠） |
| B_ref2va：14.6 / 12.0 / 13.5 / 17.8 | 全程平滑，从第一帧起就是沙漠 |

耗时（首条，冷）：A 178 s / 186 s，B 291 s / 351 s（fl2va / ref2va）。

**结论（与提示词设计的预期一致，且可量化）**：

1. **fl2va 把首帧钉死**：即使提示词要求沙漠，第 0 帧仍然是输入图（PSNR 24.5、相关 0.989），
   然后在 1 s 内切到沙漠。它不是"忽略提示词"，而是"先满足关键帧，再追文字"，于是文案与
   关键帧矛盾时必然出现一次硬切。
2. **ref2va 不钉帧**：同一张图当参考，第 0 帧就已经是沙漠（相关 −0.225），角色（斗篷、耳朵、
   体型）被带过去，全程平滑。这正是"把主体放进新场景"该有的行为。
3. **同场景时两者都成立**，差别只在首帧保真：fl2va 23.0 dB / 0.970 高于 ref2va 19.6 dB / 0.951
   ——ref2va 会重新构图（狼的位置、明暗都变了），即使提示词描述的是同一场景。

**选型口径**：要"动起来的就是这张图"用 fl2va，且提示词必须描述这张图里的世界；要"把这个角色放进别的场景"用 ref2va，且首帧不要指望等于参考图。用错形态不会报错，只会得到硬切或换脸。

产物：`/nfs-output/vdn-h3/task-compare/{A,B}_{fl2va,ref2va}.mp4` 与逐秒抽帧。

---

## 六、上线前必须知道的三件事

1. **别用 ModelScope 上那份带水印的 pruned 文件**。`wxm58420/…_0909` 与官方文件逐张量相同，
   但被注入了 `modelup_watermark_6397d3ba9501c8d5`（F32[16]，+322 B）；这个 key 不在
   `model.diffusion_model.` 前缀下，转换器收尾的 `unmapped` 检查会直接拒。
   `zhouwenbin1994/…` 是干净镜像（sha 与作者仓一致），**唯一价值是国内拉 v2 快**。
2. **flow_shift 是 VDN 制品的属性，不是 `model_index.json` 的**。四份 VDN 制品都在
   `metadata.json` 的 `metadata.video_shift / audio_shift / turbo_num_steps` 里写着
   `12.0 / 3.0 / 8`，`VDNCheckpoint.schedule_shifts` 读的就是它们，加载时覆盖分区声明值。
   实测：把 v2 的 `model_index.json` 从 12.0 改成 6.0 并重启，产物**逐字节相同**
   （sha `dfea228e…`），说明这个字段在这条链路上是惰性的；两臂实际都跑在 12.0 上，
   所以 5.4 的对比是同一调度下的对比。
3. **未剪枝没有曲线表的坑，但多了体积**：61.7 GiB BF16 / 44 GB INT8（v1.3 是 37.5 GiB / 19.5 GB）。
   5 s/768p 稳态 139 s vs 122 s（+14%），冷启动后的第一条 347 s vs 174 s——**冷启动差异远大于稳态**，
   容量规划要看冷启动。要把它当现网档，得先按 15/18/20 s@1080p 重夹容量。

---

## 七、产物

```text
/nfs-data/models/MiniMax-H3-Singularity-v2/             源（34 GB，sha 校验过）
/nfs-data/models/MiniMax-H3-Singularity-v2-partition/   61.7 GiB BF16，535 tensors
/nfs-data/models/MiniMax-H3-Singularity-v2-VDN/         烘完 VDN（未投影 turbo）
/nfs-data/models/MiniMax-H3-Singularity-v2-VDN-INT8/    44 GB，fl2va 形态
/nfs-data/models/MiniMax-H3-Singularity-v2-VDN-INT8-ref2va/  同批 shard 硬链接，ref2va 形态
/nfs-output/vdn-h3/singularity-v2-ab/                   A/B 两条片子 + 对比帧
```

复现命令见 `tools/minimax_h3/convert_comfy_convrot_to_partition.py` 的 docstring 与本文第四节。
