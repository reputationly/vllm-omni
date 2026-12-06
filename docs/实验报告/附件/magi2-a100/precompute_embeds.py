"""Precompute MAGI-2 prompt embeddings on a 4-GPU box.

The 27B Qwen encoder does not fit one 40 GiB card, so the encode phase spreads
its 64 blocks over the four cards and the resulting context tensors are cached
for the inference process, which then never loads the encoder.
"""

import os

import torch

from vllm_omni.diffusion.models.magi2.conditioning import Magi2Qwen35TextEncoder
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import DEFAULT_NEGATIVE_PROMPT

CKPT = os.environ.get("ENC_CKPT", "/root/magi2-local/text_encoder")
OUT = os.environ.get("OUT", "/root/magi2-embeds.pt")
PROMPT = os.environ.get(
    "PROMPT",
    "A red fox walks through fresh snow while wind moves the pine branches.",
)

ndev = torch.cuda.device_count()
encoder = Magi2Qwen35TextEncoder(CKPT, dtype=torch.bfloat16, layer_devices=[f"cuda:{i}" for i in range(ndev)])
torch.cuda.synchronize()

data = {}
for text in (PROMPT, DEFAULT_NEGATIVE_PROMPT):
    data[text] = encoder.encode(text).to("cpu")
    print(f"encoded {len(text)} chars -> {tuple(data[text].shape)}", flush=True)

torch.save(data, OUT)
print(f"saved {OUT} with {len(data)} entries", flush=True)
