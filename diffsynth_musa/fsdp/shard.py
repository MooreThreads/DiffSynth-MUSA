"""Manual FSDP2 sharding helpers for frozen encoders.

These functions apply ``torch.distributed.fsdp.fully_shard`` to selected
sub-modules of an encoder to reduce memory.  They must be called after the
distributed process group is initialized.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def shard_text_encoder(text_encoder, mesh, param_dtype=torch.bfloat16):
    """Apply FSDP2 sharding to text_encoder to save memory.

    The text_encoder should expose a ``blocks`` attribute (list of layers).
    """

    print(f"[FSDP2] Sharding text_encoder with mesh: {mesh}")
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    # Shard each block first, then the whole model.
    for block in text_encoder.blocks:
        fully_shard(block, mp_policy=mp_policy, mesh=mesh)
    fully_shard(text_encoder, mp_policy=mp_policy, mesh=mesh)

    return text_encoder


def shard_image_encoder(image_encoder, mesh, param_dtype=torch.bfloat16):
    """Apply FSDP2 sharding to image_encoder (WanImageEncoder) to save memory.

    WanImageEncoder wraps XLMRobertaCLIP whose visual backbone is a
    VisionTransformer.  The transformer blocks live in an ``nn.Sequential``
    (not ``nn.ModuleList``), so we shard each AttentionBlock, the visual
    transformer, then the full model.
    """

    print(f"[FSDP2] Sharding image_encoder with mesh: {mesh}")
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    # Reshape any 0-dim (scalar) parameters so they can be sharded.
    for name, param in image_encoder.named_parameters():
        if param.dim() == 0:
            parts = name.split('.')
            module = image_encoder
            for p in parts[:-1]:
                module = getattr(module, p)
            attr_name = parts[-1]
            setattr(module, attr_name, nn.Parameter(param.data.reshape(1)))

    visual_transformer = image_encoder.model.visual
    for block in visual_transformer.transformer:
        fully_shard(block, mp_policy=mp_policy, mesh=mesh)

    fully_shard(visual_transformer, mp_policy=mp_policy, mesh=mesh)
    fully_shard(image_encoder, mp_policy=mp_policy, mesh=mesh)

    return image_encoder


__all__ = ["shard_text_encoder", "shard_image_encoder"]
