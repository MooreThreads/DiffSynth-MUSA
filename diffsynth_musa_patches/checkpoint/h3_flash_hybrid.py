"""Opt-in MiniMax-H3 FlashAttention selective-checkpoint experiment.

This module is intentionally separate from the default H3 path. It wraps
individual DiT blocks before Accelerate/FSDP preparation and caches only the
native MUSA FlashAttention forward tuple. The default training entrypoint is
unchanged unless MINIMAX_H3_HYBRID_FLASH is enabled.
"""

from __future__ import annotations

import os

import torch

from torch_musa.distributed import HybridCheckpointConfig, apply_hybrid_checkpoint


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
    if selected_count == 0:
        return False

    apply_hybrid_checkpoint(
        dit.blocks,
        HybridCheckpointConfig(
            num_layers=selected_count,
            save_list=(op,),
            cpu_save_list=(),
        ),
    )

    print(
        "[MiniMax-H3][hybrid] attention-only checkpoint enabled "
        f"selected_layers={list(range(selected_count))} total_layers={num_layers}",
        flush=True,
    )
    return True
