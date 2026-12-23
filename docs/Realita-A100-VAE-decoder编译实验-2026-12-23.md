# SenseNova-Realita：视频 VAE decoder torch.compile 实测（2026-12-23）

## 结论（384×384 / 3 段，FP8，4×A100-40G）

**对一次性离线出片没有收益，明显更慢，已回滚。**

| 配置 | preprocess | prefill | loop | decode 合计 | 其中 video | runner generate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 不编译（FP8，普通） | 14.7 s | 6.2 s | 18.1 s | 36.9 s | **5.3 s** | **85.97 s** |
| `torch.compile(vae.decoder, dynamic=False)` 首次 | 36.4 s | 4.1 s | 17.9 s | 112.7 s | **78.3 s** | **182.6 s** |
| 第二个进程，同一容器，Inductor 磁盘缓存已热 | 31.1 s | 5.1 s | 18.0 s | 48.5 s | **18.1 s** | **115.5 s** |

- 第一次调用的 video 时间从 5.3 s 涨到 78.3 s，主要是首次编译开销。
- 第二个进程复用 Inductor 磁盘缓存后 video 仍要 18.1 s，**仍是普通 5.3 s 的 3.4 倍**，
  generate 115.5 s vs 85.97 s（+34%）。所以不是“首帧编译一次，后面就变快”的收益。
- 这是两个独立的 runner 进程（第二个进程仍然要重建 `torch.compile` 的包装和加载图缓存），
  对离线一次性任务这就是实际流程。没有测试同一进程连续多次 generate 的真正稳态。
- 已回滚 `vae.py` 的 compile 开关（补丁：`/nfs-output/realita_a100_20261222/realita_vae_compile_attempt.patch`）。

## 实现尝试

在 `VAEHandler` 增加 `maybe_compile_video_decoder()`（仅当
`VLLM_OMNI_REALITA_VAE_COMPILE=1` 时生效），在 `create_video_decoder()` 里对
`self.vae.decoder` 做 `torch.compile(decoder, dynamic=False)`；与官方 LightX2V 的
`vae_use_compile` 同一类优化。VAE 每个 7-latent window 形状固定，所以比 DiT 的
变长 KV 循环更适合编译，但 384 实测仍然抵消不了编译/图成本。

## 文件

- 不编译 FP8：`/nfs-output/realita_a100_20261222/test_384_fp8_detail.log`
- 编译冷启动：`/nfs-output/realita_a100_20261222/test_384_vaecompile.log`
- 编译热缓存第二进程：`/nfs-output/realita_a100_20261222/test_384_vaecompile_warm2.log`
  （warm1 日志同路径 `...warm1.log`）
