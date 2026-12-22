"""Ulysses sequence parallelism for FSDP2 training."""

import torch
import torch.nn.functional as F

from .ulysses import SeqAllGather, SeqAllToAll4D, set_ulysses_group, shard_sequence


def _register_hooks(model, blocks, attentions, head, group):
    """Split tokens and positions once per forward, then gather the head output."""
    size = group.size()
    if not blocks or len(blocks) != len(attentions):
        raise ValueError("Expected one self-attention module per block")
    if any(attn.num_heads < 1 or attn.num_heads % size for attn in attentions):
        raise ValueError("The number of attention heads must be divisible by cp_size")

    first_block = blocks[0]
    valid_length = 0
    local_freqs = None

    def reset_state(module, inputs):
        nonlocal valid_length, local_freqs
        valid_length = 0
        local_freqs = None

    def shard_block(block, inputs):
        nonlocal valid_length, local_freqs
        x, freqs = inputs[0], inputs[-1]
        if local_freqs is None:
            valid_length = freqs.size(0)
            local_freqs = shard_sequence(freqs, 0, group)
        if block is first_block:  # Checkpoint recomputation also receives the full input.
            x = shard_sequence(x, 1, group)
        return x, *inputs[1:-1], local_freqs

    @torch.compiler.disable
    def pre_attention(attn, inputs):
        if not valid_length:
            raise RuntimeError("Shard inputs before the first block")
        heads = attn.num_heads * size

        def exchange(x):
            x = SeqAllToAll4D.apply(x.unflatten(-1, (heads, -1)), 2, 1, group)
            return x[:, :valid_length].flatten(2).contiguous()

        return tuple(exchange(x) for x in inputs)

    @torch.compiler.disable
    def post_attention(attn, inputs, output):
        padding = -valid_length % size
        if padding:
            output = F.pad(output, (0, 0, 0, padding))
        output = output.unflatten(-1, (attn.num_heads, -1))
        return SeqAllToAll4D.apply(output, 1, 2, group).flatten(2)

    def gather_output(module, inputs, output):
        return SeqAllGather.apply(output, group)[:, :valid_length]

    # The training loop may call blocks directly, bypassing the backbone's forward.
    model.register_forward_pre_hook(reset_state)
    for block, attn in zip(blocks, attentions):
        block.register_forward_pre_hook(shard_block)
        attn.num_heads //= size
        attn.register_forward_pre_hook(pre_attention)
        attn.register_forward_hook(post_attention)
    head.register_forward_hook(gather_output)


def configure_fsdp(root, dp_size):
    """One FSDP2 reduce-scatter computes SUM(world) / dp_size = AVG_DP(SUM_CP)."""
    modules = [m for m in root.modules() if hasattr(m, "set_gradient_divide_factor")]
    if not modules:
        raise RuntimeError("Ulysses requires FSDP2 after accelerator.prepare()")
    if any(not hasattr(m, "set_force_sum_reduction_for_comms") for m in modules):
        raise RuntimeError("Ulysses requires FSDP2 set_force_sum_reduction_for_comms support")
    for module in modules:
        # MCCL does not support the NCCL PreMulSum custom reduction op.
        module.set_force_sum_reduction_for_comms(True)
        module.set_gradient_divide_factor(float(dp_size))


def apply_ulysses(model, accelerator, get_layers):
    """Call before accelerator.prepare(). get_layers(model) returns blocks, attentions, head.

    Blocks take (x, ..., freqs). Each attention takes flattened (q, k, v) and exposes num_heads.
    """
    config = accelerator.parallelism_config
    if config is None or not config.cp_enabled:
        return
    if not accelerator.is_fsdp2:
        raise ValueError("Ulysses requires FSDP2")
    if getattr(model, "_ulysses_enabled", False):
        raise RuntimeError("Context parallel is already enabled on this model")

    mesh = accelerator.torch_device_mesh
    group = mesh.get_group("cp")
    dp_size = config.data_parallel_size
    dp_rank = mesh.get_local_rank("dp") if dp_size > 1 else 0

    blocks, attentions, head = get_layers(model)
    _register_hooks(model, blocks, attentions, head, group)
    set_ulysses_group(group)
    model._ulysses_enabled = True

    # Seed once after model initialization. CP peers share the same logical DP rank.
    torch.manual_seed(torch.initial_seed() + dp_rank)

    def configure_once(module, inputs):
        # FSDP2 wrapping finishes in accelerator.prepare().
        configure_fsdp(module, dp_size)
        handle.remove()

    handle = model.register_forward_pre_hook(configure_once)
    accelerator.print(f"[ContextParallel] cp_size={config.cp_size} dp_size={dp_size}")
