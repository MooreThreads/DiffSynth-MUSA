"""Opt-in MiniMax-H3 FlashAttention selective-checkpoint experiment.

This module is intentionally separate from the default H3 path.  It wraps
individual DiT blocks before Accelerate/FSDP preparation and caches only the
native MUSA FlashAttention forward tuple.  The default training entrypoint is
unchanged unless MINIMAX_H3_HYBRID_FLASH is enabled.
"""

from __future__ import annotations

import os

import torch

from .hybrid_checkpoint import (
    HybridCheckpointPolicy,
    create_hybrid_checkpoint_contexts,
    hybrid_checkpoint_wrapper,
    set_hybrid_offload_handler,
)


def apply_h3_flash_hybrid_checkpoint(dit):
    """Wrap selected H3 blocks with attention-only selective checkpointing."""

    if os.environ.get("MINIMAX_H3_HYBRID_FLASH", "0").lower() in {
        "0", "false", "off", "no"
    }:
        return False

    op = torch.ops.aten._flash_attention_forward.default
    num_layers = len(dit.blocks)
    selected_count = int(
        os.environ.get("MINIMAX_H3_HYBRID_FLASH_LAYERS", str(num_layers))
    )
    selected_count = max(0, min(selected_count, num_layers))
    selected_layers = set(range(selected_count))

    # No CPU bucket is used in this first experiment: saved tuples stay on GPU.
    set_hybrid_offload_handler(num_layers)

    for layer_idx, block in enumerate(dit.blocks):
        if layer_idx not in selected_layers:
            continue

        def context_fn(op=op):
            def policy(ctx, func, *args, **kwargs):
                if func == op:
                    return HybridCheckpointPolicy.MUST_SAVE
                return HybridCheckpointPolicy.PREFER_RECOMPUTE

            return create_hybrid_checkpoint_contexts(policy)

        dit.blocks[layer_idx] = hybrid_checkpoint_wrapper(
            block,
            context_fn=context_fn,
            preserve_rng_state=True,
        )

    print(
        "[MiniMax-H3][hybrid] attention-only checkpoint enabled "
        f"selected_layers={sorted(selected_layers)} total_layers={num_layers}",
        flush=True,
    )
    return True
