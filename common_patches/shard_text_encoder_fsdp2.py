from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
import torch
def shard_text_encoder_fsdp2(text_encoder, mesh, param_dtype=torch.bfloat16):
    """Apply FSDP2 sharding to text_encoder to save memory.

    This must be called after distributed process group is initialized.
    The text_encoder should have a 'blocks' attribute (list of layers).
    """
    

    print(f"[FSDP2] Sharding text_encoder with mesh: {mesh}")
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    # Shard each block first, then the whole model
    for block in text_encoder.blocks:
        fully_shard(block, mp_policy=mp_policy, mesh=mesh)
    fully_shard(text_encoder, mp_policy=mp_policy, mesh=mesh)

    return text_encoder