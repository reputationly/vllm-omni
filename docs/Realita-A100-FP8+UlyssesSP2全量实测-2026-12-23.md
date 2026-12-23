# SenseNova-Realita：FP8 + Ulysses SP2（TP2×SP2）全量实测（2026-12-23）

## 结论

**FP8 + Ulysses SP2 已在 4×A100-40G 上跑通全量 26 段，并且是当前最快的配置：**
`Omni.generate` **932.10 s**（对比原 BF16 最优 1031.76 s，−9.7%），
单卡峰值 **约 29,980 MiB**（低于 BF16 的 32,759 MiB）。
速度提升来自 Ulysses 序列并行，但幅度只有约 10%；仍远未实时。

配置：`tensor_parallel_size=2`，`ulysses_degree=2`（`sequence_parallel_size=2`），
`text_encoder_tp_size=4`，online FP8（A100 自动走 W8A16 Marlin），
1 个请求，768×1344，4 steps，seed 42，26 个 motion segments。

## 全量结果对比

| 指标（26 段，768×1344，4 steps） | BF16 TP4 最优 | FP8 TP4 | **FP8 + Ulysses SP2（TP2）** |
| --- | ---: | ---: | ---: |
| Omni 初始化 | 136.4 s | 160.2 s | 146.8 s |
| `Omni.generate` | 1031.76 s | 1067.33 s | **932.10 s** |
| 127-chunk 循环 | 752.5 s | 808.5 s | **676.0 s** |
| 脚本总耗时 | 1286.14 s | 1349.58 s | **1198.14 s** |
| 单卡显存峰值 | 32,759 MiB | 25,029 MiB | **29,980 MiB** |
| 主机 MemAvailable 最低 | 72.3 GB | 102.4 GB | 71.9 GB |

- 相对 BF16 最优：generate −99.7 s（−9.7%），总耗时 −88.0 s（−6.8%）。
- 相对 FP8 TP4：generate −135.2 s（−12.7%），chunk 循环 −132.5 s（−16.4%）。
- 输出：2147 帧 / 768×1344 / 24 fps / 89.458 s / 32 kHz 双声道 AAC；ffprobe 与 BF16 版完全同规格。
- 输出与 BF16 不是逐像素相同：平均绝对像素差 **2.16/255**（约 0.85%），
  帧 std 0.2760 vs 0.2763。抽帧看过正常；尚未做正式画质盲评。

阶段计时（FP8+Ulysses 全量，来自 `[realita-timing]`）：
`preprocess 29.9 s + prefill 4.4 s + loop 676.0 s + decode 207.9 s`
（decode 内：setup 64.2 s、video 130.6 s、audio 13.1 s）。

## 实现

- `RealitaTransformer` 的流式自写 block loop 增加 Ulysses：
    - 按 Ulysses group 把当前的 sequence rows 切成 SP 份（支持不能整除的
    `seq_lens=[base+1...base]`，直接使用 vllm_omni 的
    `_ulysses_all_to_all_any_qkv` / `_ulysses_all_to_all_any_o`）；
    - 在 qkv_proj + q/k norm 之后把 Q/K/V 从“序列分片、全部本地 TP head”
    all-to-all 成“完整序列、SP 之后的 head 分片”；
    - 以完整序列更新原有流式 KVCache（每 rank 存自己 head 分片的未旋转 K/V）；
    - attention + SDPA 之后逆 all-to-all 回序列分片，再做 out_proj / MLP；
    - 循环结束后 all-gather 完整 hidden，再做 final projection（保持外部输出布局不变）。
    - `ulysses_degree=1` 时保持原路径；`ring_degree/allgather_degree/cfg_parallel_size`
    仍拒绝；只支持 pure Ulysses（sequence_parallel_size == ulysses_degree）。
- `run_realita_smoke.py` 新增 `--ulysses-degree`，并打印到启动日志。
- 复现：`--tp 2 --text-encoder-tp 4 --ulysses-degree 2
  --quantization-config '{"method":"fp8"}'`。

## 产物

- 视频：`/nfs-output/realita_a100_20261222/official_27_refa2v_full_fp8_ulysses/27_refa2v_full.mp4`
- summary：`.../official_27_refa2v_full_fp8_ulysses/summary.json`
- 日志：`/nfs-output/realita_a100_20261222/official_27_refa2v_full_fp8_ulysses.log`
- 监控：`.../official_27_refa2v_full_fp8_ulysses.monitor.csv`
- 384 先导：`.../test_384_ulysses/`（153.4s，与 TP4 相比单次有波动，但全量对比见上）

## 备注

- 384 小样与同条件 TP4 对比时，单次运行噪声很大（preprocess 14–66 s 波动），
  不能下结论；本次全量给出同配置的确定数值。
- 仍未接近实时：2147 帧 / 932.1 s ≈ **2.30 fps** 端到端，Ulysses 后的
  127-chunk loop 也只有 **3.18 fps**（24 fps 还差约 7.5×）。
- 可继续方向：SLA 稀疏注意力（H3 历史 15s 片 −22% 去噪）、
  KV/compile 重构、或 SP4+TP1（当前 40GB 下 FP8 全量 DiT 权重约 31GB，先要做内存评估）。
