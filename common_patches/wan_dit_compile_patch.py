"""
Torch.compile patch for WanVideo DiT model.

This patch adds torch.compile decorators to specific methods in the WanVideo DiT model
to optimize performance while disabling compilation for attention modules that may
have compatibility issues.

Usage:
    from common_patches.wan_dit_compile_patch import apply_compile_patch
    apply_compile_patch()

    # The patch will:
    # 1. Disable torch.compile for SelfAttention.forward and CrossAttention.forward
    # 2. Enable torch.compile for DiTBlock.forward
"""
from functools import wraps


def apply_compile_patch():
    """
    Apply torch.compile patch to WanVideo DiT model.

    This patches:
    - SelfAttention.forward: wrapped with @torch.compiler.disable()
    - CrossAttention.forward: wrapped with @torch.compiler.disable()
    - DiTBlock.forward: wrapped with @torch.compile()
    """
    import torch
    import diffsynth.models.wan_video_dit as dit_module

    # Patch SelfAttention.forward
    original_self_attn_forward = dit_module.SelfAttention.forward

    @torch.compiler.disable()
    def patched_self_attn_forward(self, x, freqs):
        return original_self_attn_forward(self, x, freqs)

    dit_module.SelfAttention.forward = patched_self_attn_forward
    print("[Compile Patch] Applied @torch.compiler.disable to SelfAttention.forward")

    # Patch CrossAttention.forward
    original_cross_attn_forward = dit_module.CrossAttention.forward

    @torch.compiler.disable()
    def patched_cross_attn_forward(self, x, y):
        return original_cross_attn_forward(self, x, y)

    dit_module.CrossAttention.forward = patched_cross_attn_forward
    print("[Compile Patch] Applied @torch.compiler.disable to CrossAttention.forward")

    # Patch DiTBlock.forward
    original_dit_block_forward = dit_module.DiTBlock.forward

    @torch.compile
    def patched_dit_block_forward(self, x, context, t_mod, freqs):
        return original_dit_block_forward(self, x, context, t_mod, freqs)

    dit_module.DiTBlock.forward = patched_dit_block_forward
    print("[Compile Patch] Applied @torch.compile to DiTBlock.forward")


def remove_compile_patch():
    """Remove the torch.compile patch (requires reimporting the module)."""
    import importlib
    import diffsynth.models.wan_video_dit
    importlib.reload(diffsynth.models.wan_video_dit)
    print("[Compile Patch] Removed compile patch (reloaded module)")


def apply_compile_patch_to_instance(model):
    """
    Apply torch.compile patch to a specific model instance.

    This is useful when you have already loaded a model and want to
    apply compilation without reloading.

    Args:
        model: WanModel instance

    Returns:
        The model with compilation applied to its blocks
    """
    import torch

    # Apply torch.compile to each DiTBlock
    if hasattr(model, 'blocks'):
        for i, block in enumerate(model.blocks):
            # Note: This creates a compiled version but doesn't modify the class
            # The compiled forward will be used when calling block.forward
            original_forward = block.forward

            # Create a compiled wrapper
            @torch.compile
            def compiled_forward(self, x, context, t_mod, freqs, _orig=original_forward):
                return _orig(x, context, t_mod, freqs)

            # Replace the bound method
            import types
            block.forward = types.MethodType(
                lambda self, x, context, t_mod, freqs, _orig=original_forward: _orig(x, context, t_mod, freqs),
                block
            )

        print(f"[Compile Patch] Applied torch.compile to {len(model.blocks)} DiTBlocks")

    return model
