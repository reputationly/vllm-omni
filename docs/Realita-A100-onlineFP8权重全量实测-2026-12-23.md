# SenseNova-Realita on 4×A100-40G：在线 FP8 权重实测（2026-12-23）

## 0. 先纠正上一版结论

上一版报告里写「A100 不能跑 FP8」是不准确的。严格说法是：

- A100 (sm80) **没有原生 FP8 Tensor Core**：`torch._scaled_mm` 报 `>=9.0 or 8.9`，
  `vllm current_platform.supports_fp8()` 返回 `False`；
- 但 vLLM 的 `quantization_config={"method":"fp8"}` 在 A100 上会自动走
  **weight-only FP8 + BF16 激活，Marlin 混合精度 GEMM**（W8A16），**能跑**；
- 千问 Image（Qwen-Image-2.1）之前正是用的这条路：
  `--diffusion-quantization-config={"method":"fp8","ignored_layers":["*img_mlp*"]}`。
  它日志里的原话是：
  `Your GPU does not have native support for FP8 computation but FP8 quantization is being used.
  Weight-only FP8 compression will be used leveraging the Marlin kernel.`
  其 t2i 1024² 实测 FP8 2.85 s vs BF16 2.51 s——FP8 比 BF16 还略慢，
  但比修复前误用的 `torchao_int8_weight_only` 的 217 s 快约 70 倍，而且显存省一半。
  所以「Qwen Image 用 FP8 最快」应理解为相对那个失效的 INT8 路线；不是原生 FP8 加速。

## 1. Realita 接入 online FP8 的改动

1. `RealitaTransformer.__init__` 把 `od_config.quantization_config` 传给
   `MiniMaxH3DiTModel(quant_config=...)`（H3 的 linear 已经支持通用 vLLM 量化配置）。
2. `RealitaTransformer.load_weights` 不再把缺失的 `*.weight_scale` 当成错误：
   online FP8 的 208 个 `weight_scale` 是加载后由
   `_process_weights_after_loading()` 从 BF16 权重现场量化的；所有真实权重都加载成功。
3. runner 新增 `--quantization-config '{"method":"fp8"}'`（原样传给 Omni 的
   `quantization_config`；默认不启用量化）。

启动日志出现：

```text
MarlinFP8ScaledMMLinearKernel runs QuantKey(f8e4m3fn,scale(f32,dynamic,per_tensor),symmetric)
activations as unquantized.
```

即这是 **W8A16**：权重 FP8、激活仍是 BF16，利用 A100 的 BF16 Tensor Core 与 Marlin kernel。

## 2. 结果（完整 26 段，768×1344，4 steps）

| 指标 | BF16（上一轮 opt） | online FP8 | 变化 |
| --- | ---: | ---: | ---: |
| `Omni.generate` | **1031.76 s** | **1067.33 s** | +35.57 s / **+3.45%（慢）** |
| 127-chunk 去噪循环 | 752.5 s | 808.5 s | +56.0 s / +7.4% |
| generate 中其余部分 | 279.3 s | 258.8 s | −20.5 s |
| init | 136.4 s | 160.2 s | 加载/量化更慢，且受NFS冷热影响 |
| 总耗时 | 1286.14 s | 1349.58 s | +4.9% |
| 单卡峰值显存（四卡相同） | 32,759 MiB | **约 25,029 MiB** | **−7.6 GiB/卡（约 −24%）** |
| 主机 MemAvailable 最低 | 72.3 GB | 102.4 GB | +30 GB |
| 输出帧 std | 0.2763 | 0.2742 | 接近 |
| 与 BF16 帧的平均绝对差 | — | 2.83 / 255 | 未做人工盲评 |

384×384 / 3 段（同核心代码）出现轻微相反的结果：BF16 generate 133.56 s vs FP8 127.36 s
（−4.6%），但 chunk 循环是 15.6 → 18.7 s。小样例受初始化/预填充波动影响大；
26 段全量才用于结论。

结论：**FP8 能跑，但在这套 Realita + 4×A100 上不是提速档，是省显存档**
（generate 慢约 3.4%，单卡显存少约 7.6 GiB）。它把 32.8 GiB 的峰值压到 25.0 GiB，
这 14 GiB 左右的余量可以用于后续「VAE decode overlap」等优化。
另：输出与 BF16 不同（量化本身的数值差），用不用要看画质验收。

## 3. 产物

- FP8 输出视频：`/nfs-output/realita_a100_20261222/official_27_refa2v_full_fp8/27_refa2v_full.mp4`
- summary：`.../official_27_refa2v_full_fp8/summary.json`
- 日志：`/nfs-output/realita_a100_20261222/official_27_refa2v_full_fp8.log`
- GPU/内存监控：`.../official_27_refa2v_full_fp8.monitor.csv`
- 384 小样：`/nfs-output/realita_a100_20261222/test_384_fp8/`
- 384 同条件 BF16 复测：`/nfs-output/realita_a100_20261222/test_384_bf16_again/`
