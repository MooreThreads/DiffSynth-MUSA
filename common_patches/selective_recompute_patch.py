"""
Selective Gradient Checkpointing Patch

This patch enables selective gradient checkpointing for DiT models.
Instead of applying gradient checkpointing to all layers, only the
specified number of layers (from the beginning) will use checkpointing,
reducing computational overhead while still saving VRAM.

IMPORTANT: This patch modifies gradient_checkpoint_forward to support
selective checkpointing via thread-local state. The model_fn_wan_video
is patched to accept recompute_num_layers and set the state before
calling the block iteration.

Usage:
    # In your training script, import this patch (auto-applied on import):
    from common_patches import selective_recompute_patch

    # Then use the new command line argument:
    python train.py --recompute_num_layers 4 ...

Parameters:
    --recompute_num_layers N  : Number of layers (from the beginning) to apply gradient checkpointing.
                                Default: -1 (meaning all layers, same as original behavior)
                                Set to 0 to disable checkpointing entirely.
                                Set to a positive number to checkpoint only the first N layers.

Example:
    # For a 40-layer model, checkpoint only the first 10 layers:
    python train.py --recompute_num_layers 10 ...

    # For a 14B model with 36 layers, checkpoint the first 4 layers:
    python train.py --recompute_num_layers 4 ...

Strategy explanation:
    - recompute_num_layers = -1: All layers use checkpointing (original behavior)
    - recompute_num_layers = 0: No checkpointing (fastest, most VRAM)
    - recompute_num_layers = N > 0: Only first N layers use checkpointing
      (trade-off between speed and VRAM)
"""

import threading
import torch

# Flag to prevent double patching
_PATCH_APPLIED = False

# Thread-local state for selective checkpointing
_selective_ckpt_state = threading.local()


def get_selective_ckpt_state():
    """Get current selective checkpointing state."""
    return getattr(_selective_ckpt_state, 'enabled', False), \
           getattr(_selective_ckpt_state, 'block_id', 0), \
           getattr(_selective_ckpt_state, 'checkpoint_until', -1)


def set_selective_ckpt_state(enabled=False, reset_block_id=True, checkpoint_until=-1):
    """Set selective checkpointing state."""
    _selective_ckpt_state.enabled = enabled
    _selective_ckpt_state.checkpoint_until = checkpoint_until
    if reset_block_id:
        _selective_ckpt_state.block_id = 0


def increment_block_id():
    """Increment block ID counter."""
    current = getattr(_selective_ckpt_state, 'block_id', 0)
    _selective_ckpt_state.block_id = current + 1
    return current


def add_recompute_num_layers_arg():
    """Add --recompute_num_layers argument to the argument parser."""
    from diffsynth.diffusion import parsers

    original_add_gradient_config = parsers.add_gradient_config

    def patched_add_gradient_config(parser):
        parser = original_add_gradient_config(parser)
        try:
            parser.add_argument(
                "--recompute_num_layers",
                type=int,
                default=-1,
                help="Number of layers (from the beginning) to apply gradient checkpointing. "
                     "-1 means all layers (default), 0 means no checkpointing, "
                     "N > 0 means only the first N layers."
            )
        except:
            pass  # Argument already exists
        return parser

    parsers.add_gradient_config = patched_add_gradient_config


def patch_gradient_checkpoint_forward():
    """Patch gradient_checkpoint_forward to support selective checkpointing."""
    from diffsynth.core.gradient import gradient_checkpoint as gc_module

    original_gc_forward = gc_module.gradient_checkpoint_forward

    def selective_gradient_checkpoint_forward(
        model,
        use_gradient_checkpointing,
        use_gradient_checkpointing_offload,
        *args,
        **kwargs,
    ):
        """Gradient checkpoint forward with selective checkpointing support."""
        enabled, block_id, checkpoint_until = get_selective_ckpt_state()

        # Apply selective checkpointing logic if enabled
        if enabled and use_gradient_checkpointing:
            # Only checkpoint layers 0 to checkpoint_until-1
            should_checkpoint = (block_id < checkpoint_until)

            if not should_checkpoint:
                use_gradient_checkpointing = False
                use_gradient_checkpointing_offload = False

        # Increment block ID for next call (if selective checkpointing is enabled)
        if enabled:
            increment_block_id()

        # Call original function
        return original_gc_forward(
            model,
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            *args,
            **kwargs,
        )

    # Replace in module
    gc_module.gradient_checkpoint_forward = selective_gradient_checkpoint_forward

    # Also update the import in wan_video pipeline
    from diffsynth.pipelines import wan_video
    wan_video.gradient_checkpoint_forward = selective_gradient_checkpoint_forward

    # Update in core gradient module
    from diffsynth.core import gradient as core_gradient
    core_gradient.gradient_checkpoint_forward = selective_gradient_checkpoint_forward

    # Update the import in core __init__.py (this is what gets imported)
    import diffsynth.core
    diffsynth.core.gradient_checkpoint_forward = selective_gradient_checkpoint_forward

    return original_gc_forward


def patch_wan_video_model_fn():
    """Patch model_fn_wan_video() to support selective gradient checkpointing."""
    from diffsynth.pipelines import wan_video

    original_model_fn = wan_video.model_fn_wan_video

    def patched_model_fn_wan_video(
        dit,
        motion_controller=None,
        vace=None,
        vap=None,
        animate_adapter=None,
        latents=None,
        timestep=None,
        context=None,
        clip_feature=None,
        y=None,
        reference_latents=None,
        vace_context=None,
        vace_scale=1.0,
        audio_embeds=None,
        motion_latents=None,
        s2v_pose_latents=None,
        vap_hidden_state=None,
        vap_clip_feature=None,
        context_vap=None,
        drop_motion_frames=True,
        tea_cache=None,
        use_unified_sequence_parallel=False,
        motion_bucket_id=None,
        pose_latents=None,
        face_pixel_values=None,
        longcat_latents=None,
        sliding_window_size=None,
        sliding_window_stride=None,
        cfg_merge=False,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        control_camera_latents_input=None,
        fuse_vae_embedding_in_latents=False,
        recompute_num_layers=-1,  # New parameter
        **kwargs,
    ):
        # Calculate checkpoint_until_layer
        num_layers = len(dit.blocks)
        if recompute_num_layers < 0:
            checkpoint_until_layer = num_layers  # All layers
        elif recompute_num_layers == 0:
            checkpoint_until_layer = 0  # No layers
        else:
            checkpoint_until_layer = min(recompute_num_layers, num_layers)

        # Determine if selective checkpointing should be enabled
        # (only if we're not using the default behavior of all layers)
        selective_enabled = use_gradient_checkpointing and (checkpoint_until_layer != num_layers)

        # Print info once per model
        if selective_enabled or (use_gradient_checkpointing and checkpoint_until_layer == 0):
            print_once_key = f"_selective_ckpt_printed_{id(dit)}"
            if not hasattr(dit, print_once_key):
                setattr(dit, print_once_key, True)
                if checkpoint_until_layer == 0:
                    print(f"[SelectiveRecompute] Disabled gradient checkpointing for all {num_layers} layers")
                else:
                    print(f"[SelectiveRecompute] Enabling gradient checkpointing for layers 0-{checkpoint_until_layer-1} "
                          f"(first {checkpoint_until_layer} of {num_layers} layers)")

        # Set thread-local state for selective checkpointing
        set_selective_ckpt_state(
            enabled=selective_enabled,
            reset_block_id=True,
            checkpoint_until=checkpoint_until_layer
        )

        try:
            # Call original function
            result = original_model_fn(
                dit=dit,
                motion_controller=motion_controller,
                vace=vace,
                vap=vap,
                animate_adapter=animate_adapter,
                latents=latents,
                timestep=timestep,
                context=context,
                clip_feature=clip_feature,
                y=y,
                reference_latents=reference_latents,
                vace_context=vace_context,
                vace_scale=vace_scale,
                audio_embeds=audio_embeds,
                motion_latents=motion_latents,
                s2v_pose_latents=s2v_pose_latents,
                vap_hidden_state=vap_hidden_state,
                vap_clip_feature=vap_clip_feature,
                context_vap=context_vap,
                drop_motion_frames=drop_motion_frames,
                tea_cache=tea_cache,
                use_unified_sequence_parallel=use_unified_sequence_parallel,
                motion_bucket_id=motion_bucket_id,
                pose_latents=pose_latents,
                face_pixel_values=face_pixel_values,
                longcat_latents=longcat_latents,
                sliding_window_size=sliding_window_size,
                sliding_window_stride=sliding_window_stride,
                cfg_merge=cfg_merge,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                control_camera_latents_input=control_camera_latents_input,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                **kwargs,
            )
        finally:
            # Reset state after call
            set_selective_ckpt_state(enabled=False, reset_block_id=True, checkpoint_until=-1)

        return result

    wan_video.model_fn_wan_video = patched_model_fn_wan_video
    return original_model_fn


def get_recompute_info(num_layers, recompute_num_layers):
    """Get human-readable info about which layers will be checkpointed."""
    if recompute_num_layers < 0:
        return f"All {num_layers} layers will use gradient checkpointing"
    elif recompute_num_layers == 0:
        return "No layers will use gradient checkpointing"
    else:
        checkpoint_until = min(recompute_num_layers, num_layers)
        return f"Layers 0-{checkpoint_until-1} (first {checkpoint_until}) will use gradient checkpointing"


# Auto-apply patch on import
def _auto_apply():
    global _PATCH_APPLIED
    if not _PATCH_APPLIED:
        add_recompute_num_layers_arg()
        patch_gradient_checkpoint_forward()
        patch_wan_video_model_fn()
        _PATCH_APPLIED = True
        print("[SelectiveRecompute] Patch applied: --recompute_num_layers argument available")


_auto_apply()
