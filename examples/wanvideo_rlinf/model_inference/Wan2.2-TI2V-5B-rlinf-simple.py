"""
RLinf TI2V-5B Minimal Inference Test

Verifies that the rlinf model can be loaded and run a single denoising step
with action conditioning on MUSA/CUDA. This is a minimal smoke test, not
a full autoregressive generation loop.

Usage:
    cd <PROJECT_ROOT>
    python examples/wanvideo_rlinf/model_inference/rlinf_inference.py
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
import imageio.v3 as iio
from tqdm import tqdm

sys.path.insert(0, "<WORKSPACE>/<UPSTREAM_DIFFSYNTH_ROOT>")
sys.path.insert(0, "<PROJECT_ROOT>")

import diffsynth_musa_patches
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig


# =============================================================================
# Config
# =============================================================================
MODEL_DIR = "/path/to/models/RLinf-Wan-LIBERO-Spatial"
DATA_DIR = os.path.join(MODEL_DIR, "dataset_reorganized")
# Auto-detect device: use "musa" if torch_musa is available, else "cuda"
if torch.musa.is_available():
    DEVICE = "musa:0"
else:
    DEVICE = "cuda:0"
DTYPE = torch.bfloat16
HEIGHT = 256
WIDTH = 256


def main():
    print("=" * 60)
    print("RLinf TI2V-5B Inference Smoke Test")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Load pipeline
    # ------------------------------------------------------------------
    print("\n[Step 1] Loading pipeline...")
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=DTYPE,
        device="cpu",
        model_configs=[
            ModelConfig(
                path=os.path.join(MODEL_DIR, "model-00001.safetensors"),
                offload_device="cpu",
            ),
            ModelConfig(
                path=os.path.join(MODEL_DIR, "Wan2.2_VAE.pth"),
                offload_device="cpu",
            ),
        ],
        tokenizer_config=None,
        redirect_common_files=False,
    )
    print(f"  DiT: {type(pipe.dit).__name__}")
    print(f"  TI2V2={pipe.dit.TI2V2}, five_frame_condition={pipe.dit.five_frame_condition}")
    print(f"  action_mlp1: {hasattr(pipe.dit, 'action_mlp1')}")
    print(f"  action_mlp2: {hasattr(pipe.dit, 'action_mlp2')}")

    # ------------------------------------------------------------------
    # Step 2: Move models to GPU
    # ------------------------------------------------------------------
    print("\n[Step 2] Moving models to GPU...")
    pipe.dit.to(DEVICE)
    pipe.vae.to(DEVICE)
    pipe.device = DEVICE  # Update pipeline device so encode/decode use GPU
    print(f"  DiT device: {next(pipe.dit.parameters()).device}")
    print(f"  VAE device: {next(pipe.vae.parameters()).device}")

    # ------------------------------------------------------------------
    # Step 3: Load one frame from dataset as input image
    # ------------------------------------------------------------------
    print("\n[Step 3] Loading input data...")
    seed_dir = os.path.join(DATA_DIR, "step_0", "seed_0")
    rgb = np.load(os.path.join(seed_dir, "rgb.npy"), mmap_mode="r")
    actions = np.load(os.path.join(seed_dir, "actions.npy"), mmap_mode="r")
    # Take frame 0, env 0
    frame_np = rgb[0, 0]  # (H, W, C) uint8
    input_image = Image.fromarray(frame_np)
    print(f"  Input image: {input_image.size}")

    # ------------------------------------------------------------------
    # Step 4: Encode image with VAE → context latents
    # ------------------------------------------------------------------
    print("\n[Step 4] Encoding input image with VAE...")
    # Encode 5 copies (input_image + 4 context frames = 5 frames → latent positions 0:2)
    input_images = [input_image] + [input_image] * 4  # 5 frames
    vae_dtype = next(pipe.vae.parameters()).dtype
    input_tensor = pipe.preprocess_video(input_images, torch_dtype=vae_dtype)
    context_z = pipe.vae.encode(input_tensor, device=pipe.device, tiled=False)
    context_z = context_z.to(dtype=pipe.torch_dtype, device=pipe.device)
    print(f"  Context latents shape: {context_z.shape}")

    # ------------------------------------------------------------------
    # Step 5: Prepare noise and action
    # ------------------------------------------------------------------
    print("\n[Step 5] Preparing noise and action...")
    num_frames = 9 + 4  # window=9 → 13 latent temporal positions
    length = (num_frames - 1) // 4 + 1  # 4
    z_dim = pipe.vae.model.z_dim
    h = HEIGHT // pipe.vae.upsampling_factor  # 32
    w = WIDTH // pipe.vae.upsampling_factor   # 32

    noise = torch.randn(1, z_dim, length, h, w, dtype=DTYPE, device=DEVICE)
    print(f"  Noise shape: {noise.shape}")

    # Place context latents in positions 0:2
    latents = noise.clone()
    latents[:, :, 0:2] = context_z

    # Prepare action: [num_frames, 7] → action for each frame
    # Use first 13 actions from env 0
    act_np = actions[:13, 0].copy()  # [13, 7]
    act_np[0] = [0., 0., 0., 0., 0., 0., -1.]
    action = torch.from_numpy(act_np).to(dtype=DTYPE, device=DEVICE)  # [13, 7]

    # Frame index
    idx = np.array([0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    print(f"  Action shape: {action.shape}")
    print(f"  Action[0] (gripper open): {action[0].tolist()}")
    print(f"  Action[1]: {action[1].tolist()}")

    # ------------------------------------------------------------------
    # Step 6: Full denoising loop with scheduler
    # ------------------------------------------------------------------
    print("\n[Step 6] Running full denoising loop...")
    # Use 5 steps for faster generation (default is 50)
    num_steps = 5
    pipe.scheduler.set_timesteps(num_steps, denoising_strength=1.0, shift=3)
    print(f"  Num steps: {num_steps}")
    print(f"  Timesteps: {pipe.scheduler.timesteps.cpu().numpy()}")

    # Store context latents to preserve them during generation
    context_latents = latents[:, :, 0:2].clone()

    for step_id, timestep in tqdm(enumerate(pipe.scheduler.timesteps)):
        timestep = timestep.to(dtype=DTYPE, device=DEVICE).unsqueeze(0)

        with torch.no_grad():
            noise_pred = pipe.model_fn(
                dit=pipe.dit,
                latents=latents,
                timestep=timestep,
                context=None,
                clip_feature=None,
                y=None,
                action=action,
                idx=idx,
                bs_1=True,
                fuse_vae_embedding_in_latents=True,
                use_gradient_checkpointing=False,
                use_gradient_checkpointing_offload=False,
                cfg_merge=False,
                vace_scale=1.0,
                use_unified_sequence_parallel=False,
                cfg_scale=1.0,
            )

        # Check for NaN/Inf
        if torch.isnan(noise_pred).any() or torch.isinf(noise_pred).any():
            print(f"  Step {step_id}: ERROR - Noise pred contains NaN or Inf!")
            break

        # Denoising step
        latents = pipe.scheduler.step(noise_pred, timestep, latents)

        # Preserve context frames (keep first 2 latent positions clean)
        latents[:, :, 0:2] = context_latents[:, :, 0:2]

    print(f"  Final latents range: [{latents.min().item():.4f}, {latents.max().item():.4f}]")

    # ------------------------------------------------------------------
    # Step 7: Decode output latents with VAE
    # ------------------------------------------------------------------
    print("\n[Step 7] Decoding output latents with VAE...")

    with torch.no_grad():
        decoded = pipe.vae.decode(latents, device=pipe.device, tiled=False)
    print(f"  Decoded shape: {decoded.shape}, dtype: {decoded.dtype}")

    # Save as MP4 video
    output_dir = "outputs/rlinf_inference_test"
    os.makedirs(output_dir, exist_ok=True)

    # decoded shape: [B, C, F, H, W] or [B, F, C, H, W]
    if len(decoded.shape) == 5:
        # Handle different VAE output formats
        if decoded.shape[1] == 3:  # [B, C, F, H, W]
            decoded = decoded.permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]
        # Now decoded is [B, F, C, H, W]
        frames = decoded[0]  # [F, C, H, W]
    else:
        frames = decoded[0]

    num_frames = frames.shape[0]
    print(f"  Number of frames: {num_frames}")

    # Convert frames to numpy array for imageio
    # frames: [F, C, H, W] -> [F, H, W, C] uint8
    # VAE output is in range [-1, 1], need to convert to [0, 255]
    frames_np = frames.cpu().float().numpy()
    # Convert from [-1, 1] to [0, 1], then to [0, 255]
    frames_np = ((frames_np + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    # Transpose from [F, C, H, W] to [F, H, W, C]
    frames_np = frames_np.transpose(0, 2, 3, 1)

    # Save as MP4
    mp4_path = os.path.join(output_dir, "test_output.mp4")
    fps = 10
    iio.imwrite(mp4_path, frames_np, fps=fps, codec='libx264', quality=8)
    print(f"  Saved MP4 video to {mp4_path}")

    # Save input image for reference
    input_image.save(os.path.join(output_dir, "test_input.png"))
    print(f"  Saved input image to {output_dir}/test_input.png")

if __name__ == "__main__":
    main()
