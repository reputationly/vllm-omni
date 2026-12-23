# SenseNova-Realita 单节点编译与 FP8 验证（2026-12-23）

> **更正（2026-12-23）**：本文第二节说 A100 不能跑 FP8 只表示它没有**原生 FP8 Tensor Core**。vLLM 的 online `quantization_config={"method":"fp8"}` 在 A100 上仍会走 **weight-only FP8 (W8A16) + Marlin**；后续已给 Realita 接上并跑通。详见 `/nfs-output/realita_a100_20261222/FP8_WEIGHT_ONLY_REALITA_2026-12-23.md`。

## 结论

- **DiT torch.compile 目前不能带来单节点提速**。384×384 / 3 段同条件对比：
  eager = 166.1 s generate，默认 Dynamo recompile 上限 = 174.7 s（+5.2%），
  把上限从 8 提到 64 反而 = 239.9 s（+44%）。根因是 Realita 的自定义循环
  每个 block 调用 `get_and_update_kv_cache`，Dynamo 对每个 block 的 dict 做 guard，
  在 50 个 block 里很快撞上 recompile_limit（8 或 64），得不到可用的整段编译。
- **A100（sm80）不能跑 FP8 计算**：`torch._scaled_mm` 在 cu132/2.14 上直接报
  “only supported on CUDA devices with compute capability >= 9.0 or 8.9”；
  同镜像 `vllm.platforms.current_platform.supports_fp8()` 返回 **False**。
  LightX2V 的量化文档也只把 fp8-vllm / fp8-sgl 列在 H100/H200/H800/RTX40 系列，
  fp8-f16-accum（本 Realita 768p 实时预设用的）列在 RTX 5090 (SM120)；A100 对应的是
  INT8 路径（int8-vllm / int8-sgl / int8-torchao）。
- 所以单节点 4×A100 目前无法用 FP8；要继续只在量化方向提速，只能考虑 INT8
  （之前 H3 的实测 W8A16 基本不提速、W8A8 会丢动作，所以优先级也不高）。

## 一、torch.compile 实测

runner 新增 `--compile`（`enforce_eager=not args.compile`；默认仍是 eager），
pipeline 新增 `setup_compile()`，对 `RealitaTransformer.forward` 做
`torch.compile(..., dynamic=True)`；`VLLM_OMNI_REALITA_COMPILE_RECOMPILE_LIMIT`
可在实验里调高 Dynamo 的 recompile 预算。

| 384×384 / 3 段 | eager 基线（重新跑） | compile，默认 limit=8 | compile，limit=64 |
| --- | ---: | ---: | ---: |
| `Omni.generate` | **166.1 s** | 174.7 s (+5.2%) | 239.9 s (+44.4%) |
| 15-chunk 循环 | **15.7 s** | 27.0 s | 26.7 s |
| generate 后处理 | 6.0 s | 5.5 s | 6.4 s |
| 输出帧 sha256 | 772ae0e4…（与优化版一致） | 不同 | 不同 |

说明：init/total 的时间因为 NFS 冷热和模型加载波动较大，不能用来比较编译收益；
上表比较的是 `generate_seconds` 与 chunk 循环。eager 基线 384 输出哈希和之前
`test_384_parallel_frames.npy` 相同（772ae0…），说明新增的 compile 钩子不影响默认路径。

compiled 失败的直接日志证据（两种 limit 都出现）：

```text
torch._dynamo hit config.recompile_limit (8)
function: 'get_and_update_kv_cache' (.../kv_cache.py:79)
last reason: 16/7: not self._buffers[7]
    block[self._entry_key] = (stable_key.detach(), stable_value.detach())  # kv_cache.py:107
```

## 二、FP8 硬件探针

在 gpu47 的 vllm-omni 镜像（torch 2.14.0+cu132）内：

```text
torch.cuda.get_device_capability() -> (8, 0)
torch.float8_e4m3fn exists -> True                  # 只代表 dtype 能存
torch._scaled_mm(...) -> RuntimeError: only supported on compute capability >= 9.0 or 8.9
torch.mm(fp8, fp8) -> NotImplementedError: "addmm_cuda" not implemented for 'Float8_e4m3fn'
vllm current_platform.supports_fp8() -> False
```

LightX2V 预设有 FP8 权重（约 63 GB），官方 RefA2V 768p 实时预设用的是
`dit_quant_scheme=fp8-f16-accum`、`text_encoder_quant_scheme=fp8-sgl`、
`video_vae_quant_scheme=fp8-f16-accum`；这些 FP8 方案不在 A100 的支持列表中。
没有下载 63 GB FP8 权重做空跑验证，因为上述内核/平台门槛在加载前就已确定；
即使把 FP8 权重量化文件反量化成 BF16 再跑，也退化成 BF16，不会比现有 BF16 快。

## 三、当前结论/下一步

已确认的路线：

- 有效：VAE 解码 4 路并行（上一轮：generate 1388.7→1031.8 s）；uint8 memmap；采样 std。
- 无效：torch.compile 外层 forward（本轮，见上）。
- 不可行：A100 的 FP8 Tensor Core 计算（本轮）。
- 无收益：H3 历史实验里 SageAttention2 在 sm80 只有 2–10%，
  INT8 W8A16 基本不提速、W8A8 损画质。

还没做但可能继续的方向（都要额外工程与画质验证）：

1. 把 KVCache 改成可被 Dynamo 静态追踪的扁平 tensor（去掉每 block dict），
   重新试 torch.compile / CUDA graph，先打 752.5 s 的 chunk 循环；
2. SLA 稀疏注意力（H3 历史 15 s 片曾少 22% 去噪时间，需重新接入 Realita 并盲评）；
3. Ulysses SP（官方用 SP4/SP8；但 A100 40G 装不下 BF16 全量权重，需先量化/offload）；
4. VAE decode 与去噪重叠（官方 vae_decode_overlap；40G 显存会与 DiT 打架，需先腾出显存）。

产物/日志：

- `/nfs-output/realita_a100_20261222/test_384_nocompile/`（eager 基线，summary.json）
- `/nfs-output/realita_a100_20261222/test_384_compile/`（limit=8）
- `/nfs-output/realita_a100_20261222/test_384_compile64/`（limit=64）
- 对应 `.log`
