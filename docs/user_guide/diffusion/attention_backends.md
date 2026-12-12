# Diffusion Attention Backends

Use this page to select and configure a diffusion attention backend. Backend-
specific installation, tuning, and compatibility details live in separate
guides so that the selection contract stays easy to scan.

Diffusion attention backend selection applies to DiT attention in image and
video generation models. It does **not** change autoregressive LLM attention,
which uses vLLM's attention selector.

For the internal selector, registry, and platform contract, see
[Attention Backend Selection](../../design/feature/attention_backend_selection.md).

## Choose a guide

| Need | Guide |
| --- | --- |
| Select a conservative or platform-native dense kernel | [Dense Backends](attention_backends/dense_backends.md) |
| Use FlashInfer trtllm-gen FMHA, Skip-Softmax, or TRTLLM SAGE quantization | [TRTLLM Attention](attention_backends/trtllm.md) |
| Install and use SageAttention 2.2 or SageAttention3 | [SageAttention](attention_backends/sage.md) |
| Use INT8 SPARGE top-k sparse attention on Intel XPU | [SPARGE Attention](attention_backends/sparge.md) |
| Match training or rollout kernels loaded from Hugging Face | [Hugging Face Hub Backends](attention_backends/huggingface_hub.md) |
| Use block-sparse video attention on Ascend NPU | [RainFusion](attention_backends/rainfusion.md) |
| Use FastVideo VSA with FastWan2.2-TI2V-5B or FastH3 MiniMax-H3 on CUDA | [FastVideo VSA](attention_backends/fastvideo_vsa.md) |
| Run VDN-H3 (Video DeltaNet MiniMax-H3) hybrid-attention checkpoints on CUDA | [VDN-H3 Hybrid Attention](attention_backends/vdnh3_attn.md) |
| Switch attention at fixed denoising steps or noise levels | [Attention Schedules](attention_backends/schedules.md) |

## Backend options

| Value | Family | Primary use | Detail |
| --- | --- | --- | --- |
| `TORCH_SDPA` | Dense | Conservative reference; always available | [Dense Backends](attention_backends/dense_backends.md#torch_sdpa) |
| `FLASH_ATTN` | Dense | FlashAttention 4/3/2 depending on the installed package and GPU | [Dense Backends](attention_backends/dense_backends.md#flash_attn) |
| `CUDNN_ATTN` | Dense | Mask-heavy DiTs on Blackwell with cuDNN 9.5 or newer | [Dense Backends](attention_backends/dense_backends.md#cudnn_attn) |
| `FLASHINFER_ATTN` | Dense or quantized | FlashInfer batch prefill; optional mixed Q/K and V dtypes | [Dense Backends](attention_backends/dense_backends.md#flashinfer_attn) |
| `TRTLLM_ATTN` | Dense, sparse, or quantized | Datacenter Blackwell with `head_dim=128` and compatible packed paths | [TRTLLM Attention](attention_backends/trtllm.md) |
| `SAGE_ATTN` | Quantized | SageAttention 2.2 INT8 attention | [SageAttention](attention_backends/sage.md#sage_attn) |
| `SAGE_ATTN_3` | Quantized | SageAttention3 on Blackwell | [SageAttention](attention_backends/sage.md#sage_attn_3) |
| `SPARGE_ATTN` | Block sparse + quantized | INT8 Q/K SPARGE top-k attention on Intel XPU | [SPARGE Attention](attention_backends/sparge.md) |
| `FLASH_ATTN_HUB` | Hub kernel | FlashAttention 2 from Hugging Face `kernels` | [Hugging Face Hub Backends](attention_backends/huggingface_hub.md) |
| `FLASH_ATTN_3_HUB` | Hub kernel | FlashAttention 3 from Hugging Face `kernels` on Hopper or newer | [Hugging Face Hub Backends](attention_backends/huggingface_hub.md) |
| `RAINFUSION_ATTN` | Block sparse | MindIE-SD RainFusion video attention on Ascend NPU | [RainFusion](attention_backends/rainfusion.md) |
| `SLA_ATTN` | Block sparse | SLA (Sparse-Linear Attention) top-k block-sparse attention, CUDA/Triton | [SLA_ATTN backend](#sla_attn-backend-and-sparsity-distilled-checkpoints) |
| `SLA_SAGE2_ATTN` | Block sparse, quantized | SLA top-k block selection computed with SpargeAttn's INT8 SageAttention2 kernel | [SageAttention](attention_backends/sage.md#sla_sage2_attn) |
| `FASTVIDEO_VSA` | Block sparse | FastVideo variable sparse self-attention for FastWan2.2-TI2V-5B and FastH3 MiniMax-H3 on CUDA | [FastVideo VSA](attention_backends/fastvideo_vsa.md) |
| `VDNH3_ATTN` | Hybrid window | Frame-window softmax of VDN-H3 hybrid attention; the model adds the linear branch | [VDN-H3 Hybrid Attention](attention_backends/vdnh3_attn.md) |

## Configuration

Backend selection is resolved in this order:

1. `--diffusion-attention-config` per-role configuration.
2. `--diffusion-attention-backend` or `DIFFUSION_ATTENTION_BACKEND` as a
   global default.
3. The current platform's default.

`--diffusion-attention-backend` is shorthand for
`--diffusion-attention-config.default.backend`. Do not pass it together with an
explicit `default.backend` in the structured configuration.

### Global default

```bash
vllm-omni serve <model> --diffusion-attention-backend FLASH_ATTN

# Backwards-compatible environment variable
export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN
```

### Per-role configuration

Roles are declared by each diffusion model. Common categories are `self` and
`cross`; a model may also use a more specific role such as
`ltx2.audio_to_video`. Resolution order is:

1. Exact `per_role[role]` match.
2. Category `per_role[role_category]` match.
3. `default`.
4. Platform default.

```bash
# Dotted flags
vllm-omni serve <model> \
  --diffusion-attention-config.default.backend FLASH_ATTN \
  --diffusion-attention-config.per_role.cross.backend TORCH_SDPA

# Equivalent JSON
vllm-omni serve <model> \
  --diffusion-attention-config \
  '{"default":{"backend":"FLASH_ATTN"},"per_role":{"cross":{"backend":"TORCH_SDPA"}}}'
```

### Python API

```python
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionSpec,
    OmniDiffusionConfig,
)

config = OmniDiffusionConfig(
    diffusion_attention_config=AttentionConfig(
        default=AttentionSpec(backend="FLASH_ATTN"),
        per_role={"cross": AttentionSpec(backend="TORCH_SDPA")},
    ),
    ...,
)
```

Backend-specific typed blocks are documented with their consumers:

- `quant`: [FlashInfer](attention_backends/dense_backends.md#flashinfer-quantized-attention)
  and [TRTLLM SAGE](attention_backends/trtllm.md#sage-quantization), plus
  [MindIE-SD execution options](../quantization/quantized_kvcache.md#mindie-sd-quantization-options)
  for `FLASH_ATTN` on Ascend.
- `skip_softmax`: [TRTLLM Skip-Softmax](attention_backends/trtllm.md#skip-softmax).
- `sparge`: [SPARGE Attention](attention_backends/sparge.md#configuration).
- `block_sparse`: [RainFusion](attention_backends/rainfusion.md#configuration).
- `fastvideo_vsa_topk`: [FastVideo VSA](attention_backends/fastvideo_vsa.md#choose-top-k).

## Platform defaults

### Blackwell (sm_100 / sm_103 / sm_120 / sm_121)

The CUDA auto-route preference is:

1. `TRTLLM_ATTN` on datacenter Blackwell (sm_100/sm_103) when FlashInfer is
   available, `head_dim=128`, and the model declares a compatible packed or
   mask-free path.
2. `CUDNN_ATTN` when cuDNN 9.5 or newer is available.
3. `FLASHINFER_ATTN` when FlashInfer is available but cuDNN is too old.
4. `FLASH_ATTN` when a compatible package is installed.
5. `TORCH_SDPA`.

`TRTLLM_ATTN` is not auto-selected on workstation Blackwell
(sm_120/sm_121), for other head dimensions, or for paths that require an
unsupported mask.

### Hopper, Ada, and Ampere

The CUDA auto-route uses `FLASH_ATTN` when available and otherwise falls back
to `TORCH_SDPA`. `CUDNN_ATTN` and `FLASHINFER_ATTN` remain explicit options.

Other platforms validate an explicit backend and choose their own default
through the platform implementation. Check the startup log to confirm the
resolved backend.

## Choosing a backend manually

Override the platform default when you need:

- a correctness reference (`TORCH_SDPA`);
- a backend-specific workaround;
- training/rollout kernel alignment (Hub backends); or
- an explicitly validated sparse or quantized speedup.

The startup log prints the resolved backend and whether it came from explicit
configuration or platform defaulting. If no resolution message appears, check
earlier logs for diffusion-stage initialization failures.

## Reference benchmark

The following BF16 results were measured on an sm_120 RTX Pro 6000 Blackwell
with the same prompt and seed across runs. Treat them as reference results, not
portable guarantees.

| Model | Shape | `TORCH_SDPA` | `CUDNN_ATTN` | `FLASHINFER_ATTN` |
| --- | --- | ---: | ---: | ---: |
| HunyuanVideo-1.5 (T2V) | 480p / 33f / 50 steps | 147.05 s | **73.02 s** | 127.84 s |
| Wan 2.2 14B (T2V) | 480p / 33f / 40 steps | 117.75 s | 117.17 s | **115.07 s** |
| Qwen-Image (T2I) | 1024² / 50 steps | 17.41 s | **15.14 s** | 16.02 s |
| FLUX.2-dev (T2I) | 1024² / 50 steps, TP=2 | 53.62 s | **53.30 s** | 54.94 s |

Mask-heavy DiTs favored `CUDNN_ATTN`; lighter-mask or TP-saturated workloads
were close enough that users should benchmark their exact model and shape.

## Unified attention quantization (`diffusion_kv_cache_dtype`)

`diffusion_kv_cache_dtype` is a historically named Omni option. It requests
quantized attention **compute** for every eligible DiT attention layer; it does
not select the dtype of a persistent KV cache. It is independent of the
upstream vLLM `--kv-cache-dtype` option, which belongs to autoregressive KV
storage:

```bash
vllm-omni serve <model> --diffusion-kv-cache-dtype fp8
```

- Leaving the option unset or using `auto` keeps native dtype execution.
- `fp8` quantizes Q/K/V for the current attention call and dequantizes inside
  the attention kernel. Persistent model-owned KV storage is unaffected.
- CUDA FP8 attention uses FA3. Before quantization, vLLM's normalized Hadamard
  transform rotates Q/K within each head to reduce outlier-induced rounding
  error; V is unchanged. Non-power-of-two head dimensions use equal
  power-of-two blocks within the head.
- Ascend NPU passes BF16/FP16 Q/K/V and the selected precision to MindIE-SD's
  `quant_attention`, which performs the vendor-side quantization and attention.
- `diffusion_kv_cache_skip_steps` / `diffusion_kv_cache_skip_layers` exempt
  individual denoise steps or transformer blocks (format: `"0-9,20,25-30"`).
  Qwen-Image-2.1 on Ascend requires an explicit step-0 exclusion for its
  structural prefill; see the [Qwen-Image-2.1 configuration](../quantization/quantized_kvcache.md#qwen-image-21-on-ascend).

Backend support for `fp8`:

| Backend | Platform | Notes |
| --- | --- | --- |
| `FLASH_ATTN` | CUDA (SM90 Hopper) | FA3 FP8 |
| `FLASH_ATTN` | Ascend NPU | MindIE-SD `quant_attention` with Hadamard Q/K rotation; also `mxfp8`, `mxfp4` |
| `RAINFUSION_ATTN` | Ascend NPU | Block-sparse fp8/mxfp4 |

Backends not listed here reject the knob at startup with the list of compatible
options. Quantization is lossy; validate image/video quality against the
unquantized baseline before enabling it in production.

CUDA FP8 attention returns the input dtype (BF16 or FP16), casting FA3's BF16
output when needed. This path currently accepts dense inputs without caller
masks, packed-sequence metadata, or piecewise spans; incompatible requests fail explicitly.
FP8 attention requires FA3 on SM90 and a head dimension divisible by 16 and at
most 256; unsupported FA implementations are rejected.

Dynamic quantization adds Q/K rotation, reductions, FP8 conversion, and kernel launches.
FP8 attention can therefore be slower than BF16, especially for short
sequences. This option does not promise lower peak memory use or faster
end-to-end generation.

An explicit `diffusion_attention_config.*.quant` spec that sets `dtype_qk`,
`dtype_vo`, or `precision` conflicts with the knob and is rejected at config
load; drop one of the precision selections. `FLASH_ATTN` can select its
precision through `quant.precision` without the global knob. A
`flashinfer_backend` variant pin or MindIE-SD execution options without a
precision selection can be combined with the knob.

## Compatibility anchors

The following headings preserve links to sections that moved into dedicated
guides.

## TRTLLM_ATTN Backend and Skip-Softmax

See [TRTLLM Attention](attention_backends/trtllm.md#skip-softmax).

## TRTLLM_ATTN SAGE Quantization

See [TRTLLM Attention](attention_backends/trtllm.md#sage-quantization).

## RAINFUSION_ATTN Backend and Block-Sparse Video Attention

See [RainFusion](attention_backends/rainfusion.md).

## SLA_ATTN Backend and Sparsity-Distilled Checkpoints

`SLA_ATTN` runs [SLA](https://github.com/thu-ml/SLA) (Sparse-Linear Attention, arXiv 2509.24006)
on CUDA. It mean-pools each 64-row block of queries and keys, ranks key blocks per query block,
and attends only to the top `1 - sparsity` fraction. The kernel is pure Triton, so it needs no CUDA
build and runs anywhere Triton does, including Ampere.

**This backend is for checkpoints distilled under the same sparsity.** Weights trained for dense
attention lose quality when blocks are dropped, and a sparsity-distilled adapter run densely wastes
what it was trained for. `lightx2v/Minimax-h3-Turbo-SLA` is the first released MiniMax-H3 adapter
distilled this way, at an 85% sparsity ratio.

Two deliberate differences from `RAINFUSION_ATTN`, both to match how these adapters were trained:

- **No prefix exemption.** Selection covers the whole packed sequence, text and audio rows
  included, because upstream distilled and serves the adapter that way. `RAINFUSION_ATTN` keeps
  the prefix dense, so its realized sparsity is lower than nominal; here it is not.
- **No alignment requirement.** The kernel masks partial blocks, so any geometry runs sparse.

The reference `SparseLinearAttention` module also adds a linear-attention branch through a
trainable `proj_l`, which its own `init_weights_` zero-initialises. No released MiniMax-H3 adapter
carries `proj_l`, so this backend skips that branch — it would contribute exactly zero at the cost
of two matmuls per layer. LightX2V's own `dynamic_sparse_attn` makes the same choice.

Configuration uses the shared `block_sparse` block (same keys as `RAINFUSION_ATTN`):

```bash
vllm-omni serve /path/to/MiniMax-H3-FL2VA-Turbo4-768p-SLA-BF16 \
  --diffusion-attention-config '{"default": {"backend": "SLA_ATTN",
      "block_sparse": {"sparsity": 0.85, "start_step": 0}}}'
```

Layers the kernel cannot pay for — fewer than 32 key blocks, an exempt layer, a warmup denoise
step, a layer that does not declare `qkv_layout="BSND"`, or non-bf16/fp16 activations — delegate to
`FLASH_ATTN`. On MiniMax-H3 this means the token refiner (76 rows) stays dense automatically while
the main trunk runs sparse. Confirm from the engine's own log lines:

```text
SLA_ATTN active: sparsity=0.85 (keeps 98 of 654 key blocks), rows=41827
SLA_ATTN staying dense: 76 rows is 2 key blocks, under the 32-block threshold
```

Incompatible with ring sequence parallelism (block ranking needs the whole key sequence) — use
Ulysses SP with `ring_degree=1`.

**Selecting `SLA_ATTN` without the package aborts startup**, unlike the optional kernels that warn
and fall back. A sparsity-distilled checkpoint served on a dense path still returns valid video —
just slower and off-distribution — so a fallback would be invisible to callers and to monitoring.
Install the package, or select a different backend explicitly.

### Choosing `sparsity`

The optimum moves with sequence length, because block selection's own cost (pooling, top-k, LUT)
is fixed per layer while the attention work it removes grows with the block count. Measured on
MiniMax-H3 768p (1344×768, TP4 on A100-40G, warm steady-state, versus the same weights run dense):

| Clip length | Key blocks | Best `sparsity` | Wall-clock vs dense |
| --- | --- | --- | --- |
| 5 s | 654 | 0.7 | −11% |
| 15 s | 1716 | 0.85 | −23% |

At 5 s, `0.85` is slightly worse than `0.7` on quality and `0.5` is worse than both on *speed* —
it keeps 327 of 654 blocks, which is close enough to dense that a tuned FlashAttention wins. Treat
these as two data points, not a curve: re-measure for other resolutions and durations.

## SageAttention Installation

See [SageAttention](attention_backends/sage.md#installation).

## SageAttention3 Installation

See [SageAttention](attention_backends/sage.md#sageattention3-installation).

## HuggingFace Kernels Hub Backends

See [Hugging Face Hub Backends](attention_backends/huggingface_hub.md).
