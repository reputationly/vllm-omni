# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MiniMax-H3 DiT with ``transformer_realita`` weights, run over the Realita streaming K/V cache.

Every forward embeds one cache entry (a condition, a motion prompt or a chunk), stores its un-rotated K/V
in the cache and attends to the cache prefix followed by itself, with RoPE applied at the plan's positions.
"""

from copy import copy

import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MINIMAX_H3_ADALN_MODALITY_NUM
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.physis.h3.transformer import _reference_mlp, _reference_norm

from .kv_cache import KVCache


class RealitaTransformer(nn.Module):
    def __init__(self, od_config, transformer_config):
        super().__init__()
        local_config = copy(od_config)
        local_config.tf_model_config = transformer_config
        # On A100 (sm80) vLLM turns a generic online "fp8" config into
        # weight-only FP8 + BF16 activations via the Marlin kernel, the same
        # path the Qwen-Image deployment uses.  The H3 backbone already knows
        # how to build its linears with a QuantizationConfig.
        self.backbone = MiniMaxH3DiTModel(
            local_config,
            quant_config=local_config.quantization_config,
            diffusers_weights=True,
        )
        self.hidden_size = int(transformer_config["hidden_size"])

    @property
    def num_blocks(self) -> int:
        return len(self.backbone.blocks)

    def load_weights(self, weights):
        loaded = self.backbone.load_weights(weights)
        missing = set(dict(self.backbone.named_parameters())) - set(loaded)
        # Online vLLM quantization creates per-linear weight_scale parameters;
        # the loader fills them in process_weights_after_loading() from the
        # unquantized checkpoint, so they are not expected in ``loaded``.
        missing = {name for name in missing if not name.endswith("weight_scale")}
        if missing:
            raise ValueError(f"Realita checkpoint did not initialize: {sorted(missing)}")
        self.backbone.post_load_weights()
        return loaded

    def _time_embedding(self, timestep):
        # Fork: the native TimeEmbedder is TP-aware (its projections gather /
        # all-reduce). The PR's manual F.linear path bypasses those collectives,
        # so it is only valid for a single rank. Use the native embedder and round
        # to BF16 to keep the released model's dtype boundary.
        return self.backbone.time_embedder(timestep).to(torch.bfloat16)

    def _refine_text(self, text):
        model = self.backbone
        text, _ = model.condition_proj(text.to(torch.bfloat16))
        n = text.shape[0]
        lengths = torch.tensor([0, n], device=text.device, dtype=torch.int32)
        # Use the fork's token-refiner module (same ops as the PR's manual
        # reference_norm/attn/mlp loop, but its attention path is the one H3's
        # 4-way TP profile is validated on).
        return model.token_refiner(text, cu_seqlens=lengths, max_seqlen=n)

    @staticmethod
    def _project(layer, rows):
        value, _ = layer(rows.float())
        return value.to(torch.bfloat16)

    def forward(
        self,
        *,
        video: torch.Tensor | None,
        audio: torch.Tensor | None,
        text: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        prefix_position_ids: torch.Tensor,
        kv_cache: KVCache,
        predict: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Returns the video and audio velocities of a chunk when ``predict``; a prefill only fills the cache."""
        model = self.backbone
        device = position_ids.device
        rows = torch.zeros(position_ids.shape[0], self.hidden_size, device=device, dtype=torch.bfloat16)
        if text_indices.numel():
            rows.index_copy_(0, text_indices, self._refine_text(text[0]))
        if video_indices.numel():
            rows.index_copy_(0, video_indices, self._project(model.video_patch_proj, video[0]))
        if audio_indices.numel():
            rows.index_copy_(0, audio_indices, self._project(model.audio_patch_proj, audio[0]))
        key_positions = torch.cat((prefix_position_ids.to(device), position_ids), dim=0)
        rope_own = model.rope(position_ids.to(torch.float64)[None])
        rope_key = model.rope(key_positions.to(torch.float64)[None])
        temb = self._time_embedding(timestep)
        tags = timestep_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags
        hidden = rows
        for index, block in enumerate(model.blocks):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
            normalized = _reference_norm(hidden, block.norm1)
            modulated = normalized * (1.0 + scale_msa.index_select(0, tags)) + shift_msa.index_select(0, tags)
            attn = block.attn
            qkv, _ = attn.qkv_proj(modulated)
            q_size, kv_size = attn.num_heads * attn.head_dim, attn.num_kv_heads * attn.head_dim
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = attn.q_norm(q.reshape(-1, attn.num_heads, attn.head_dim))
            k = attn.k_norm(k.reshape(-1, attn.num_kv_heads, attn.head_dim))
            v = v.reshape(-1, attn.num_kv_heads, attn.head_dim)
            keys, values, _, _ = kv_cache.get_and_update_kv_cache(k[None], v[None], block_idx=index)
            q = attn._apply_rope(q, rope_own).to(torch.bfloat16)
            keys = attn._apply_rope(keys[0], rope_key).to(torch.bfloat16)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], keys.transpose(0, 1)[None], values[0].transpose(0, 1)[None]
            )
            out, _ = attn.out_proj(out[0].transpose(0, 1).flatten(1))
            hidden = hidden + gate_msa.index_select(0, tags) * out
            normalized = _reference_norm(hidden, block.norm2)
            modulated = normalized * (1.0 + scale_mlp.index_select(0, tags)) + shift_mlp.index_select(0, tags)
            hidden = hidden + gate_mlp.index_select(0, tags) * _reference_mlp(modulated, block.mlp)
        if not predict:
            return None
        final = model.final_layer
        shift, scale = final.adaln_proj(temb)
        normalized = _reference_norm(hidden, final.norm)
        normalized = normalized * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )
        video_out, _ = final.video_out(normalized.float())
        audio_out, _ = final.audio_out(normalized.float())
        video_out = video_out.index_select(0, video_indices).to(torch.bfloat16)[None]
        audio_out = audio_out.index_select(0, audio_indices).to(torch.bfloat16)[None]
        return video_out, audio_out
