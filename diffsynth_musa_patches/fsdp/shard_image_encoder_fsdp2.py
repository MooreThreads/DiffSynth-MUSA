from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
import torch
import torch.nn as nn


def shard_image_encoder_fsdp2(image_encoder, mesh, param_dtype=torch.bfloat16):
    """Apply FSDP2 sharding to image_encoder (WanImageEncoder) to save memory.

    WanImageEncoder wraps XLMRobertaCLIP whose visual backbone is a VisionTransformer.
    The transformer blocks are stored in a nn.Sequential (not nn.ModuleList).
    We shard each AttentionBlock inside the sequential, then the visual transformer,
    then the full model.

    This must be called after distributed process group is initialized.
    """

    print(f"[FSDP2] Sharding image_encoder with mesh: {mesh}")
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    # Fix scalar parameters: FSDP2 requires all parameters to be at least 1D.
    # XLMRobertaCLIP has log_scale as a scalar (0-dim) tensor.
    for name, param in image_encoder.named_parameters():
        if param.dim() == 0:
            # Replace scalar param with 1D by modifying the module attribute directly
            parts = name.split('.')
            module = image_encoder
            for p in parts[:-1]:
                module = getattr(module, p)
            attr_name = parts[-1]
            setattr(module, attr_name, nn.Parameter(param.data.reshape(1)))

    # Shard each transformer block in the visual backbone
    visual_transformer = image_encoder.model.visual
    for block in visual_transformer.transformer:
        fully_shard(block, mp_policy=mp_policy, mesh=mesh)

    # Shard the visual transformer as a whole
    fully_shard(visual_transformer, mp_policy=mp_policy, mesh=mesh)

    # Shard the full image_encoder model
    fully_shard(image_encoder, mp_policy=mp_policy, mesh=mesh)

    return image_encoder
