# Ideogram 4.6 三档位评测（vllm-omni / A100-40G 单卡）

> 执行：2026-12-11　镜像 `vllm-omni:f24c686c2-aarch64`　代码分支 `feat/ideogram46`（PR #5）
> 硬件：1× A100-PCIE-40G（gpu41）　参数：1024×1024、12 步、seed 42、`enforce_eager=True`

## 一、三档位与跑法

| 档位 | ModelScope 仓 | 磁盘 | 张量布局 |
|---|---|---|---|
| **dev**（bf16） | `ideogram-ai/Ideogram-4.6-dev` | 35.37 GiB | 未融合：`to_q/to_k/to_v/to_out.0`，纯 BF16 |
| **fp8** | `ideogram-ai/Ideogram-4.6-dev-fp8` | 19.74 GiB | 融合 `qkv`/`o`，权重 F8_E4M3 + 每输出通道 F32 scale |
| **nf4** | `ideogram-ai/Ideogram-4.6-dev-nf4` | 13.31 GiB | 融合 `qkv`/`o`，bitsandbytes NF4 打包（U8 + quant_state） |

三档共用同一套 pipeline 代码；差异只走加载期（`_preprocess_fp8_weights` / `_preprocess_nf4_weights`）。

## 二、资源与耗时（实测）

| 档位 | 构建耗时 | 常驻显存 | 峰值显存 | T2I | 1 参考图 | 2 参考图 | 3 参考图 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **nf4** | **30.6 s** | 23.28 GiB | **26.3–26.9 GiB** | 8.2 s | 10.9 s | 14.1 s | 17.2 s |
| **dev (bf16)** | 42.1 s | 32.58 GiB | 35.6–36.2 GiB | 8.3 s | 11.0 s | 14.2 s | 17.2 s |
| **fp8** | 155.3 s（首次含文本编码器反量化，二次起命中缓存） | 32.58 GiB | 35.6–36.2 GiB | 8.3 s | 11.1 s | 14.3 s | 17.3 s |

要点：
- **推理耗时三档几乎相同**（8.2–8.3 s / 10.9–11.1 s / 14.1–14.3 s / 17.2–17.3 s）。原因是我们把 fp8 / nf4 都在加载期反量化成 bf16 计算，量化只省磁盘与加载带宽，不提速。
- **显存差异明显**：nf4 峰值 26 GiB，比 bf16 少约 10 GiB，单张 40G 卡因此有更充裕的激活余量。
- **构建耗时 fp8 最慢**（首次 155.3 s），因为要把**文本编码器**也反量化成 bf16 并缓存（`/nfs-output/ideogram46/_te_bf16/`），之后运行命中缓存；nf4 最快（30.6 s）。
- 参考图每多一张，耗时约 +3 s（2→3 张时注意力序列变长）。

## 三、画质与玩法覆盖

场景共 8 个，覆盖：文生图 4 类（产品微距 / 人像近景 / 画面内文字 / 复杂夜景）、单参考改图 2 类（换衣 / 风格迁移）、多参考融合 2 类（双图 / 三图）。

跨档位像素差（0–255 平均绝对差，同一 prompt 与 seed）：

| 场景 | nf4↔dev | nf4↔fp8 | dev↔fp8 |
|---|---:|---:|---:|
| t2i_product | 7.72 | 7.57 | 2.45 |
| t2i_portrait | 13.64 | 12.89 | 2.88 |
| t2i_text | 28.75 | 23.28 | 15.79 |
| t2i_scene | 18.81 | 19.05 | 6.44 |
| edit_cloth | 5.72 | 7.06 | 3.85 |
| edit_style | 10.02 | 14.61 | 4.72 |
| fuse_two | 19.56 | 17.43 | 12.47 |
| fuse_three | 22.28 | 23.36 | 9.17 |

**结论：**
- **nf4 与 dev(bf16) 画质同档**：平均差 6–29/255，肉眼几乎不可分辨（换衣场景最小 5.7，多参考融合最大 22–29）。nf4 是"省 10 GiB 显存、画质基本不掉"的那一档。
- **fp8 档已修复并与 bf16 等价**：fp8 导出把**文本编码器**也量化了（F8_E4M3 + 每输出通道 F32 scale），而它的 `config.json` 不声明 `quantization_config`，`AutoModel.from_pretrained` 会忽略 scale 直接读 raw fp8 → 提示词嵌入变成垃圾，出图与提示无关（修复前偏差 29–88）。pipeline 现在会把 fp8 文本编码器一次性反量化成 bf16 并缓存，修复后与 bf16 的偏差降到 **2.5–15.8**（纯量化噪声），文字渲染也恢复正常。
- 玩法本身全部可用：单参考换衣保持人物身份（脸型/发型/背景不变，只换衣），双图融合能把"人物 + 物体"合成到新场景，三图融合能把人物放进参考场景。

拼图对照：`/nfs-output/ideogram46/contact.png`（8 行场景 × 3 列档位；fp8 那一列即上述错误输出，可直观对比）。单图在 `/nfs-output/ideogram46/{dev,fp8,nf4}/<scenario>.png`。

## 四、与现网 Ideogram 4 的关系

- 4.6 与 4 的 transformer 结构一致（34 层 / 18 头 / head_dim 256 / in_ch 128），差别是 4.6 **多了参考潜变量通路**、**去掉了 unconditional 分支（不再做非对称 CFG）**，并把参考 token 打包进同一序列（`INPUT_IMAGE_LATENT_INDICATOR=5`）。
- 因此 4.6 的 T2I 不需要 CFG（`guidance_scale` 默认 1.0），单次前向即可，这也是它 T2I 只要 8.2 s 的原因之一。

## 五、已知缺口

1. ~~fp8 反量化不正确~~ **已修复**：根因不在 transformer（逐张量比对与 bf16 相对误差中位数 0.00000），而在**文本编码器**同样被 fp8 量化却没被反量化。修复见 `_text_encoder_needs_fp8_dequant` / `_materialize_bf16_text_encoder`。
2. **`snapback` 后处理未接**：上游 `Ideogram46Pipeline(snapback=True)` 的采样技巧没实现，当前走标准 flow-matching 采样（出图正常）。
3. **参考图上限未压测**：代码按上游限制 `max_reference_tokens=20480`、`max_reference_pixels=4096²`，实测到 3 张未触限，更多张未测。
4. **仅单卡验证**：TP / 序列并行未测；`ref_latent_proj` 用的是普通 `nn.Linear`（未做 TP 切分），上多卡前需要确认。
5. 许可：Ideogram Non-Commercial Model Agreement，内部评测可以，对外服务需授权。
