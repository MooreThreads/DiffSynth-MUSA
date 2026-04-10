"""
Preprocess Dtype Patch - Fix dtype mismatch when preprocessing video/image data.

This patch modifies WanVideoUnit_InputVideoEmbedder.process() to pass the VAE's
dtype to preprocess_video(), ensuring the input tensor dtype matches the model's
expected dtype before encoding.

Problem:
  - preprocess_video() creates float32 tensors by default
  - VAE model weights may be in bfloat16
  - This causes: "RuntimeError: Input type (float) and bias type (c10::BFloat16)"

Solution:
  - Get VAE's dtype before calling preprocess_video()
  - Pass dtype to preprocess_video() to ensure consistency
"""

import torch


def _patch_preprocess_dtype():
    """Patch WanVideoUnit_InputVideoEmbedder to pass correct dtype to preprocess_video."""
    from diffsynth.pipelines.wan_video import WanVideoUnit_InputVideoEmbedder

    original_process = WanVideoUnit_InputVideoEmbedder.process

    def process_patched(self, pipe, input_video, noise, tiled, tile_size, tile_stride, vace_reference_image):
        if input_video is None:
            return {"latents": noise}

        pipe.load_models_to_device(self.onload_model_names)

        # Get VAE's dtype to ensure input tensor matches model dtype
        vae_dtype = next(pipe.vae.parameters()).dtype

        # Pass dtype to preprocess_video
        input_video = pipe.preprocess_video(input_video, torch_dtype=vae_dtype)
        input_latents = pipe.vae.encode(
            input_video,
            device=pipe.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride
        ).to(dtype=pipe.torch_dtype, device=pipe.device)

        if vace_reference_image is not None:
            if not isinstance(vace_reference_image, list):
                vace_reference_image = [vace_reference_image]
            # Also pass dtype for reference image
            vace_reference_image = pipe.preprocess_video(vace_reference_image, torch_dtype=vae_dtype)
            vace_reference_latents = pipe.vae.encode(
                vace_reference_image,
                device=pipe.device
            ).to(dtype=pipe.torch_dtype, device=pipe.device)
            input_latents = torch.concat([vace_reference_latents, input_latents], dim=2)

        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents}

    WanVideoUnit_InputVideoEmbedder.process = process_patched


def apply_preprocess_dtype_patch():
    """Apply the preprocess dtype patch."""
    _patch_preprocess_dtype()
    print("[PreprocessDtypePatch] Applied preprocess_video dtype patch for WanVideoUnit_InputVideoEmbedder")


# Auto-apply when imported
apply_preprocess_dtype_patch()
