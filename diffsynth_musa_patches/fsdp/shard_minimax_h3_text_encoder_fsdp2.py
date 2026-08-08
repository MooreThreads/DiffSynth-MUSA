"""Manual FSDP2 sharding for MiniMax-H3's frozen Qwen3-VL encoder."""

from __future__ import annotations

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def _unwrap_compiled(module):
    return getattr(module, "_orig_mod", module)


def shard_minimax_h3_text_encoder_fsdp2(text_encoder, mesh, param_dtype=torch.bfloat16):
    """Shard Qwen vision/text blocks independently of the DiT strategy.

    This mirrors the Wan text-encoder policy: repeated blocks are wrapped
    first, followed by their parents and the complete frozen encoder.
    """

    encoder = _unwrap_compiled(text_encoder)
    qwen = encoder.model
    policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    print(f"[FSDP2][Qwen] Sharding text encoder with mesh: {mesh}", flush=True)
    for block in qwen.visual.blocks:
        fully_shard(block, mp_policy=policy, mesh=mesh)

    for layer in qwen.language_model.layers:
        fully_shard(layer, mp_policy=policy, mesh=mesh)

    # Keep every non-block parameter (notably embed_tokens) owned by the
    # encoder root. Qwen3VLModel calls embed_tokens directly before invoking
    # language_model.forward(); wrapping language_model as an intermediate
    # FSDP root leaves that directly accessed weight sharded and produces a
    # Tensor/DTensor embedding mismatch.
    fully_shard(encoder, mp_policy=policy, mesh=mesh)
    return text_encoder
