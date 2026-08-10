"""Compatibility fixes for optional torch_musa FSDP2 communication paths."""

from __future__ import annotations

import os

import torch


_CUSTOM_COMM_ENV = "TORCH_MUSA_FSDP2_COMM_TYPE"
_PATCH_MARKER = "_diffsynth_skip_empty_fsdp_param_group"


def apply_fsdp2_custom_comm_empty_root_compat() -> bool:
    """Skip custom-comm installation for an FSDP root with no param group.

    Accelerate fully shards matching child modules bottom-up and then fully
    shards the root module.  The root may own no parameters after its children
    have been sharded, so its FSDP state legitimately has no parameter group.
    torch_musa 2.11 commit 992a118 assumes every FSDPModule has one when custom
    communication is enabled and dereferences ``None`` during ``prepare()``.

    Keep torch_musa's existing ``fully_shard`` wrapper and lazy setup intact;
    only guard the captured custom-communication installer.  Child modules
    with real parameter groups still receive the requested communication
    implementation.
    """
    if os.environ.get(_CUSTOM_COMM_ENV, "0") == "0":
        return False

    fully_shard = torch.distributed.fsdp.fully_shard
    closure = fully_shard.__closure__
    if closure is None:
        return False
    cells = dict(zip(fully_shard.__code__.co_freevars, closure))
    installer_cell = cells.get("_maybe_set_custom_comm")
    if installer_cell is None:
        # A newer torch_musa implementation may no longer use this wrapper.
        return False

    original_installer = installer_cell.cell_contents
    if getattr(original_installer, _PATCH_MARKER, False):
        return False

    def _safe_set_custom_comm(fsdp_module):
        fsdp_state = fsdp_module._get_fsdp_state()
        if fsdp_state._fsdp_param_group is None:
            return None
        return original_installer(fsdp_module)

    setattr(_safe_set_custom_comm, _PATCH_MARKER, True)
    installer_cell.cell_contents = _safe_set_custom_comm
    print(
        "[MiniMax-H3][fsdp2] enabled empty-root compatibility for "
        f"{_CUSTOM_COMM_ENV}={os.environ[_CUSTOM_COMM_ENV]}",
        flush=True,
    )
    return True


__all__ = ["apply_fsdp2_custom_comm_empty_root_compat"]
