# LongCat-Video-Avatar-1.6 多卡并行可行性（对照 MiniMax-H3）

- 日期：2026-11-18（**P0 已实现并实测**，见文末「实测结果」）
- 结论：**能做，但不是一个开关**——需要给 DiT 补 `_sp_plan` + 改 RoPE/条件帧索引 + 分期处理 AVC 的 KV cache。
  H3 之所以"多卡一行命令"，是它从设计上就把模型写成了 SP-aware；LongCat 家族里 **LongCat-Image 已经这么做了**（可照抄），
  LongCat-Video-Avatar 只是还没做。

---

## 1. MiniMax-H3 是怎么做多卡的

vllm-omni 的扩散多卡是四条正交能力，H3 全用上了（LongCat-Video-Avatar 目前一条都没接）：

| 能力 | 开关 | H3 的接入方式 |
| --- | --- | --- |
| **SP（Ulysses / Ring / AllGather-KV）** | `--ulysses-degree` / `--ring-degree` / `--allgather-degree`（`DiffusionParallelConfig`） | DiT 声明 `_sp_plan`（`minimax_h3_transformer.py:1512`）声明"在哪切、在哪收"；注意力层构造 vLLM `Attention(..., skip_sequence_parallel=...)`，packed 序列按 rank 切 span（`_sequence_parallel_local_span`） |
| **TP（张量并行）** | `--tensor-parallel-size` | 注意力用 `QKVParallelLinear` / `RowParallelLinear`，头数按 TP 切（`minimax_h3_transformer.py:546-568`），`tensor_parallel_size` 整除头数校验在 `:1555` |
| **VAE patch 并行** | `--vae-patch-parallel-size` | 解码按图像 patch 分片（`vllm_omni/diffusion/distributed/vae_patch_parallel.py`，Disaggregated recipe 用 4） |
| **DLO（分层 offload）** | `--distributed-layerwise-offload` 等 | 24G 卡上靠它把部分 DiT 层放 CPU |

实战组合（仓库里已有的 recipe，都是压测过的）：

- [MiniMax-H3-4090.md](../recipes/MiniMaxAI/MiniMax-H3-4090.md)：4×4090 = **TP2 × Ulysses2**，TE 走 TP、VAE patch 并行跟随卡数；
- [MiniMax-H3-RTX-PRO-5000.md](../recipes/MiniMaxAI/MiniMax-H3-RTX-PRO-5000.md)：2/4/8 卡分别是 TP1×U2、TP2×U2、TP4×U2，并给了逐项计时；
- [MiniMax-H3-Disaggregated.md](../recipes/MiniMaxAI/MiniMax-H3-Disaggregated.md)：Ulysses4 + VAE patch 4。

**关键点**：SP 不是"运行时把所有模型都切开"，而是**模型自己声明切分计划**。中枢在
[`registry.py:595-675`](../vllm_omni/diffusion/registry.py#L595-L675) 的 `_apply_sequence_parallel_if_enabled()`：

```python
plan = get_sp_plan_from_model(transformer)      # 读模型类上的 _sp_plan
if plan is None: continue                        # 没有计划 → 打 warning，SP 不生效
apply_sequence_parallel(transformer, sp_config, plan)
```

所以"能不能多卡"= **这个 transformer 有没有 `_sp_plan`，以及被切开的代码路径是否自洽**。

## 2. 同门已有先例：LongCat-Image 的 SP 就是这么接的

[`longcat_image_transformer.py:752-766`](../vllm_omni/diffusion/models/longcat_image/longcat_image_transformer.py#L752-L766) 只有三行：

```python
_sp_plan = {
    "": {"hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3)},   # 入口切序列
    "rope_preparer": {2: ..., 3: ...},                                          # RoPE 的图/文分量跟着切
    "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),          # 出口收回来
}
```

配一个 `LongCatImagePosEmbedSP` 包装器，把双流注意力的"文本复制、图像切分"表达清楚
（[`:599-605`](../vllm_omni/diffusion/models/longcat_image/longcat_image_transformer.py#L599-L605)）。
特性矩阵里 LongCat-Image 的 SP 是 ✅，LongCat-Video-Avatar 是 ❌。

**Avatar 与 Image 同源（同一套 dual-stream + 3D RoPE + 自定义 Attention），所以这条路是可复制的**，差别在 video 的时间维、条件帧和 KV cache。

## 3. LongCat-Video-Avatar 现在缺什么（逐项）

| 项 | 现状 | 要改成什么 |
| --- | --- | --- |
| `_sp_plan` | 没有 | 加：`x_embedder` 输出按 token 切（split_dim=1）、`proj_out` 处 gather、RoPE 输出跟着切 |
| `cp_split_hw` | pipeline 写死 `[1, 1]`（[`pipeline:696,702`](../vllm_omni/diffusion/models/longcat_video/pipeline_longcat_video_avatar.py#L696)） | 由 `parallel_config` 决定，或保留 (1,1) 让 `_sp_plan` 负责切分 |
| **5 处 CP 守卫** | 多说话人 mask `:306`、RoPE `:375`、自注意力 `:412`、跨注意力 `:783`、DiT 构造 `:1346` 全部 `raise NotImplementedError`；另外 `:424` 与 `:1350` 把 `cp_split_hw` 硬写成 `(1, 1)` | 逐个放开，并在构造期加"头数 % ulysses_degree == 0"校验（32 头 → 2/4 卡都整除） |
| RoPE | `if cp_split_hw[0]*cp_split_hw[1] > 1: raise`（`:374-376`），freqs 只按全局网格算 | 全局算 freq，再按本 rank 的 token span 切片（或由 `_sp_plan` 切输出） |
| 自注意力 | `VllmAttention(role="longcat_video_avatar.self")`，无 SP 参数 | 传 `scatter_idx/gather_idx`，走 Ulysses；K/V 全序列需要 all-to-all（Ulysses 自带） |
| 跨注意力（文本+音频） | `role="longcat_video_avatar.cross"`，q 来自本 rank token，kv 是复制品 | `skip_sequence_parallel=True`：本地 q × 全量 kv 直接算，零通信（H3 对不切分的注意力也是这么做的） |
| 条件帧 `num_cond_latents` | 按 token 前缀切片（`num_cond_latents * tokens_per_frame`，transformer `:466-500`） | 每个 rank 要知道自己 span 与 cond 区间的交叠，分别走 cond/noise 分支 |
| 多说话人 mask / `ref_target_masks` | 按 token 索引（3D mask） | mask 跟着 token span 切 |
| AVC 的 KV cache | `kv_cache_dict` 是跨 block、按帧的缓存 | 每 rank 只缓存自己 span 的 KV，并在跨段拼接时重新对齐（**最硬的一块**） |
| VAE 解码 | 单卡全序列解码 | 可复用现成 `vae_patch_parallel` |

## 4. 分期方案与工作量

| 阶段 | 范围 | 改动 | 估工 |
| --- | --- | --- | --- |
| **P0** | 单段 AT2V/AI2V（`num_cond_latents=0`、无多说话人）Ulysses 2/4 卡 | `_sp_plan`（3 处）+ 放开 3 个守卫 + RoPE 本地切片 + 跨注意力 `skip_sequence_parallel` + pipeline 读 parallel_config | **3–5 天** |
| **P1** | 多说话人 AI2V（bbox/mask）、参考帧 `num_ref_latents`/`mask_frame_range` | 条件帧与 mask 的 span 化，`ref_img_index` 相对定位 | **2–3 天** |
| **P2** | AVC 续写（长视频）+ KV cache 分片 | KV cache 按 rank 分片、跨段重新对齐、cond 帧重算 | **1–2 周** |

验收口径（每期都要跑）：同 seed 单卡 vs 多卡的输出逐像素差应接近 0（注意力数值误差量级），
再比耗时；用 [`bench/lc16-a100-20261118`](../bench/lc16-a100-20261118/SUMMARY.md) 的
93 帧 at2v 作为基线（单卡 160.7 s / 峰值 40.3 GB）。

## 5. 收益上限（先算清楚再投入）

用实测拆解：1 帧 35.7 s、93 帧 160.7 s → 固定开销约 **22%**，可随序列并行放大的部分约 **78%**。
按 Amdahl：

| 卡数 | 端到端加速（理想线性） | 现实预期（通信/负载不均） |
| --- | ---: | ---: |
| 2（Ulysses2） | 1.64× | 1.4–1.6× |
| 4（Ulysses4） | 2.44× | 1.9–2.3× |

对比其它"用上 4 卡"的方式：

| 方式 | 单条视频延迟 | 吞吐 | 工作量 |
| --- | --- | --- | --- |
| Ulysses SP（本方案） | **1.9–2.4×**（4 卡） | 同步提升 | 3–4 周（含 P2） |
| 4 个独立请求并发 | 不变 | **3.2×**（实测） | 0 |
| TP（照 H3 换 QKVParallel/RowParallel） | 有加速但受 all-reduce 限制，且要兼容 int8 量化层 | 提升 | 比 SP 更大，不推荐先做 |
| 组件拆卡（TE/whisper 放 GPU1） | 不变 | 不变 | 半天（但省 ~14 GB 显存，可让 40G 卡跑稳 93 帧/AVC） |

**结论：追求"单条更快"只有 SP 一条路，且天花板 2.4×；追求"同样的钱多出片"用 4 并发立刻就有 3.2×。**

## 6. 风险

1. **数值一致性**：Ulysses 会改变归约顺序，逐像素差应在 1e-3 量级；若出现可见差异，多半是 RoPE 的 span 切片错位。
2. **AVC 是主要坑**：`kv_cache_dict` 目前是实例级、按帧存，分片后跨段复用的对齐逻辑要重写，这也是 P2 单独列出来的原因。
3. **int8 通道**：注意力 in/out 投影是 `QuantizedLinear`，SP 只切序列不切权重，理论上无冲突，但要实测数值。
4. **上游走向**：H3 的 SP 是一等公民，Avatar 的 SP 目前上游（`vllm-project/vllm-omni`）也没有计划；我们做的话建议按 LongCat-Image 的 `_sp_plan` 风格提交，便于上游接受。

---

## 7. 实测结果（P0，2026-11-18）

P0 已落地在 `longcat_video_avatar_transformer.py`：`x_embedder` 后 `sp_shard` 切 token、
RoPE 按 rank 切本地 span、block 区分本地/全局 shape、出口 `sp_gather`；条件帧 / 多说话人 /
KV cache 续写在 `sp>1` 时显式报错（留给 P1/P2）。开关是 `parallel_config={"ulysses_degree": N}`
（等价 `--ulysses-degree N`）。

**93 帧 / 480p / 8 步 / int8 / 同 seed：**

| 卡数 | 耗时 | 相对单卡 | 理论上限 |
| --- | ---: | ---: | ---: |
| 1 | 160.7 s | 1.00× | — |
| 2 | 113.8 s | **1.41×** | 1.64× |
| 4 | 106.5 s | **1.51×** | 2.44× |

**数值**：单卡 vs SP 平均像素差 2.06/255，与单卡重跑固有抖动（1.27/255）同量级，
逐帧均匀、无帧边界异常，第 60 帧目视无差别（`bench/lc16-a100-20261118/cmp_93f_f60_single_vs_sp2.png`）。

**关键教训**：4 卡只比 2 卡快 1.07×——因为 SP 只切序列、不切权重，每卡仍扛整份 31 GB 权重，
注意力 all-to-all 走 PCIe，串行段（TE/VAE/音频）不变。若要继续提速必须叠 **TP**（H3 的 TP×Ulysses 就是为此）。

完整数据与产物：`bench/lc16-a100-20261118/SUMMARY.md` §四。
