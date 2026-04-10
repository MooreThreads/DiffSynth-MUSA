"""
FSDP patch for WanVideoPipeline.

This patch adds FSDP2 sharding support for the text_encoder in WanVideoPipeline.

Usage:
    from common_patches.wan_fsdp_patch import apply_fsdp_patch
    apply_fsdp_patch()

    # Then use the pipeline normally with fsdp_config
    pipe = WanVideoPipeline.from_pretrained(
        ...,
        fsdp_config={"enabled": True, "device_id": 0, "mesh": device_mesh}
    )
"""
import torch
from functools import wraps
from .fsdp import shard_model


def apply_fsdp_patch():
    """
    Apply FSDP patch to WanVideoPipeline.from_pretrained.

    This patches the from_pretrained method to accept an optional `fsdp_config`
    parameter that enables FSDP2 sharding for the text_encoder.

    Example fsdp_config:
        fsdp_config = {
            "enabled": True,
            "device_id": 0,
            "mesh": device_mesh,  # from Accelerator
            "param_dtype": torch.bfloat16,
            "fsdp_version": 2,
            "compile_text_encoder": True,  # Enable torch.compile for text_encoder
        }
    """
    from diffsynth.pipelines.wan_video import WanVideoPipeline

    original_from_pretrained = WanVideoPipeline.from_pretrained

    @classmethod
    @wraps(original_from_pretrained)
    def patched_from_pretrained(
        cls,
        model_configs,
        fsdp_config=None,
        **kwargs
    ):
        # Call original from_pretrained
        pipe = original_from_pretrained(model_configs, **kwargs)

        # Apply FSDP if config is provided
        if fsdp_config is not None and fsdp_config.get("enabled", False):
            from functools import partial

            device_id = fsdp_config.get("device_id", 0)
            mesh = fsdp_config.get("mesh", None)
            param_dtype = fsdp_config.get("param_dtype", torch.bfloat16)
            fsdp_version = fsdp_config.get("fsdp_version", 2)

            shard_fn = partial(
                shard_model,
                device_id=device_id,
                param_dtype=param_dtype,
                fsdp_version=fsdp_version,
                mesh=mesh
            )

            # Apply torch.compile to text_encoder if requested
            if fsdp_config.get("compile_text_encoder", False) and pipe.text_encoder is not None:
                print("[FSDP Patch] Compiling text_encoder with torch.compile")
                pipe.text_encoder = torch.compile(pipe.text_encoder)

            # Shard text_encoder
            if pipe.text_encoder is not None:
                print("[FSDP Patch] Sharding text_encoder")
                pipe.text_encoder = shard_fn(pipe.text_encoder)

        return pipe

    WanVideoPipeline.from_pretrained = patched_from_pretrained
    print("[FSDP Patch] Applied FSDP patch to WanVideoPipeline.from_pretrained")


def remove_fsdp_patch():
    """Remove the FSDP patch from WanVideoPipeline (if applied)."""
    from diffsynth.pipelines.wan_video import WanVideoPipeline
    from diffsynth.pipelines.wan_video import WanVideoPipeline

    # The original method is stored in the closure, but we can't easily restore it
    # Instead, we need to re-import the module
    import importlib
    import diffsynth.pipelines.wan_video
    importlib.reload(diffsynth.pipelines.wan_video)
    print("[FSDP Patch] Removed FSDP patch (reloaded module)")
