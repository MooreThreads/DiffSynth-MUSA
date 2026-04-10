<<<<<<< HEAD
import torch, os, argparse, accelerate, warnings
import sys
sys.path.insert(0, "DiffSynth-Studio-musa-patch-2")


if os.getenv("ACCELERATOR_BACKEND", "musa") == "musa":
    import musa_patches
=======
"""
Wan Training Script with optional Profiler support.

Usage:
    # Normal training
    python train.py --dataset_base_path ... --output_path ...

    # With profiler (via command line)
    python train.py --profile --exit_after_profiling ...

    # With profiler (via environment variables)
    export ENABLE_PROFILER=1
    python train.py --exit_after_profiling ...
"""

import torch, os, argparse, accelerate, warnings
import sys
sys.path.insert(0, "DiffSynth-Studio-musa-patch")

# Check if profiler is enabled (via --profile or ENABLE_PROFILER env var)
# We need to check early to import profiler utilities
def _is_profiler_enabled_from_args():
    """Check if profiler should be enabled by looking at args and env."""
    # Check environment variable first
    if os.getenv("ENABLE_PROFILER", "0") == "1":
        return True
    # Check command line args (simple check before argparse)
    if "--profile" in sys.argv:
        return True
    return False

PROFILER_ENABLED = _is_profiler_enabled_from_args()

# Import profiler utilities if enabled
if PROFILER_ENABLED:
    from tools.profile_training import (
        detect_device_type,
        get_sync_function,
        ProfilerWrapper,
        profile_from_env,
    )

if os.getenv("ACCELERATOR_BACKEND", "musa") == "musa":
    import musa_patch
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion import *
<<<<<<< HEAD

from common_patches import training_patch
from common_patches import dataset_error_handling_patch
from common_patches import preprocess_dtype_patch
from common_patches import model_fn_wan_video
from common_patches.shard_text_encoder_fsdp2 import shard_text_encoder_fsdp2

if os.getenv("ACCELERATOR_BACKEND", "musa") == "musa":
    musa_patches.patch_after_import_diffsynth()

os.environ["TOKENIZERS_PARALLELISM"] = "false"


=======
# Apply common patches (device-agnostic, works for both CUDA and MUSA)
from common_patches import training_patch
from common_patches import batch_size_patch  # noqa: F401 - imported for side effects (patches parsers and runner)
from common_patches import selective_recompute_patch  # noqa: F401 - selective gradient checkpointing

# Apply torch.compile patch for DiT model (only for CUDA, not MUSA)
# Note: MUSA disables torch.compile, so this patch is only effective on CUDA
if os.getenv("ACCELERATOR_BACKEND", "musa") != "musa":
    from common_patches import wan_dit_compile_patch
    wan_dit_compile_patch.apply_compile_patch()

if os.getenv("ACCELERATOR_BACKEND", "musa") == "musa":
    musa_patch.patch_after_import_diffsynth()
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def shard_text_encoder_fsdp2(text_encoder, mesh, param_dtype=torch.bfloat16):
    """Apply FSDP2 sharding to text_encoder to save memory.

    This must be called after distributed process group is initialized.
    The text_encoder should have a 'blocks' attribute (list of layers).
    """
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

    print(f"[FSDP2] Sharding text_encoder with mesh: {mesh}")
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    # Shard each block first, then the whole model
    for block in text_encoder.blocks:
        fully_shard(block, mp_policy=mp_policy, mesh=mesh)
    fully_shard(text_encoder, mp_policy=mp_policy, mesh=mesh)

    return text_encoder


def shard_image_encoder_fsdp2(image_encoder, mesh, param_dtype=torch.bfloat16):
    """Apply FSDP2 sharding to image_encoder to save memory.

    This must be called after distributed process group is initialized.
    The image_encoder structure is:
      image_encoder.model.visual.transformer (nn.Sequential of AttentionBlock)

    Image encoder is ~4.5 GB, sharding across 8 GPUs saves ~3.9 GB per GPU.
    """
    import torch.nn as nn
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

    print(f"[FSDP2] Sharding image_encoder with mesh: {mesh}")
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    # Convert scalar parameters to 1D for FSDP2 compatibility
    # FSDP2 doesn't support scalar (0D) parameters like log_scale
    converted = []
    for name, module in image_encoder.named_modules():
        for param_name, param in list(module.named_parameters(recurse=False)):
            if param.dim() == 0:  # Scalar parameter (0D tensor)
                new_param = nn.Parameter(param.data.reshape(1))
                setattr(module, param_name, new_param)
                full_name = f"{name}.{param_name}" if name else param_name
                converted.append(full_name)
    if converted:
        print(f"[FSDP2] Converted scalar params in image_encoder to 1D: {converted}")

    # Get the visual transformer blocks
    # Structure: image_encoder.model.visual.transformer (nn.Sequential)
    visual_transformer = image_encoder.model.visual.transformer

    # Shard each transformer block (AttentionBlock)
    for block in visual_transformer:
        fully_shard(block, mp_policy=mp_policy, mesh=mesh)

    # Shard the visual transformer module
    fully_shard(image_encoder.model.visual, mp_policy=mp_policy, mesh=mesh)

    # Shard the whole model
    fully_shard(image_encoder, mp_policy=mp_policy, mesh=mesh)

    return image_encoder


>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
<<<<<<< HEAD
        device_mesh=None,
        batch_size=1,
        recompute_num_layers=None,
=======
        batch_size=1,  # New: support batch_size > 1
        device_mesh=None,  # New: device_mesh for FSDP2 sharding of text_encoder
        recompute_num_layers=-1,  # New: selective gradient checkpointing (-1 = all layers)
        skip_models=None,  # New: skip loading specific models (comma-separated, e.g., "image_encoder")
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True
<<<<<<< HEAD
            
        self.batch_size = batch_size
        self.device_mesh = device_mesh
        
=======

        # Store batch_size
        self.batch_size = batch_size
        self.recompute_num_layers = recompute_num_layers


>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        audio_processor_config = self.parse_path_or_model_id(audio_processor_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
<<<<<<< HEAD
        
        
=======

        # Apply FSDP2 sharding to text_encoder if device_mesh is provided
        # This shards the text_encoder across GPUs to save memory (~11GB -> ~1.4GB per GPU)
        if device_mesh is not None and self.pipe.text_encoder is not None:
            print(f"[Info] Applying FSDP2 sharding to text_encoder...")
            self.pipe.text_encoder = shard_text_encoder_fsdp2(
                self.pipe.text_encoder,
                mesh=device_mesh,
                param_dtype=torch.bfloat16
            )

        # Apply FSDP2 sharding to image_encoder if device_mesh is provided
        # This shards the image_encoder across GPUs to save memory (~4.5GB -> ~0.56GB per GPU)
        if device_mesh is not None and hasattr(self.pipe, 'image_encoder') and self.pipe.image_encoder is not None:
            print(f"[Info] Applying FSDP2 sharding to image_encoder...")
            self.pipe.image_encoder = shard_image_encoder_fsdp2(
                self.pipe.image_encoder,
                mesh=device_mesh,
                param_dtype=torch.bfloat16
            )

        # Skip loading specified models (e.g., image_encoder) to save VRAM
        if skip_models is not None:
            skip_model_list = [m.strip() for m in skip_models.split(',')]
            for model_name in skip_model_list:
                if hasattr(self.pipe, model_name):
                    model = getattr(self.pipe, model_name)
                    if model is not None:
                        # Move to CPU first, then delete
                        if hasattr(model, 'to'):
                            model.to('cpu')
                        del model
                        setattr(self.pipe, model_name, None)
                        print(f"[Info] Skipped loading '{model_name}' to save VRAM")
                else:
                    print(f"[Warning] Unknown model '{model_name}' to skip. Available: text_encoder, dit, vae, image_encoder, audio_encoder")

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
<<<<<<< HEAD
        
=======

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
<<<<<<< HEAD
        self.recompute_num_layers = recompute_num_layers
        
=======

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared

<<<<<<< HEAD
    # =========================================================================
    # Step 1: VAE Encode - Encode videos to latents
    # =========================================================================
    def step_vae_encode(self, videos_list, vae, tiled=False):
        """Step 1: VAE Encode - Encode videos to latent space.

        Args:
            videos_list: List of video frame lists (each video is a list of PIL.Images)
            vae: VAE model
            tiled: Whether to use tiled encoding

        Returns:
            dict: {
                "latents": Tensor of shape (batch_size, C, T, H_latent, W_latent),
                "height": Original height,
                "width": Original width,
                "num_frames": Number of frames,
            }
        """
        if not videos_list:
            raise ValueError("No videos provided for VAE encoding")

        # Get common params from first sample
        first_video = videos_list[0]
        height = first_video[0].size[1]
        width = first_video[0].size[0]
        num_frames = len(first_video)

        # Get VAE device and dtype
        vae_device = next(vae.parameters()).device
        vae_dtype = next(vae.parameters()).dtype

        # Preprocess all videos
        preprocessed_videos = []
        for video in videos_list:
            video_tensor = self.pipe.preprocess_video(video)
            video_tensor = video_tensor.squeeze(0)  # [1, C, T, H, W] -> [C, T, H, W]
            video_tensor = video_tensor.to(dtype=vae_dtype)
            preprocessed_videos.append(video_tensor)

        # Encode videos to latents
        latents = vae.encode(preprocessed_videos, device=vae_device, tiled=tiled)
        latents = latents.to(dtype=self.pipe.torch_dtype, device=vae_device)

        return {
            "latents": latents,
            "height": height,
            "width": width,
            "num_frames": num_frames,
        }

    # =========================================================================
    # Step 2: Text Encode - Encode prompts to embeddings
    # =========================================================================
    def step_text_encode(self, prompts, text_encoder):
        """Step 2: Text Encode - Encode text prompts to embeddings.

        Args:
            prompts: List of prompt strings or a single string
            text_encoder: Text encoder model

        Returns:
            Tensor: Context embeddings of shape (batch_size, seq_len, hidden_dim)
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts:
            raise ValueError("No prompts provided for text encoding")

        # Tokenize
        ids, mask = self.pipe.tokenizer(prompts, return_mask=True, add_special_tokens=True)

        # Load text encoder to device
        self.pipe.load_models_to_device(["text_encoder"])

        # Move tokens to text encoder device
        text_encoder_device = next(text_encoder.parameters()).device
        ids = ids.to(text_encoder_device)
        mask = mask.to(text_encoder_device)

        # Encode
        prompt_embs = text_encoder(ids, mask)

        # Zero out padding positions
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_embs[i, v:] = 0

        # Convert to DiT dtype
        if self.pipe.dit is not None:
            dit_dtype = next(self.pipe.dit.parameters()).dtype
            prompt_embs = prompt_embs.to(dtype=dit_dtype)

        return prompt_embs

    # =========================================================================
    # Step 3: DiT Forward - Diffusion transformer forward pass
    # =========================================================================
    def step_dit_forward(self, latents, context, vae, num_frames, batch_size):
        """Step 3: DiT Forward - Run diffusion transformer forward pass.

        Args:
            latents: VAE encoded latents (batch_size, C, T, H, W)
            context: Text embeddings (batch_size, seq_len, hidden_dim)
            vae: VAE model (for dimension calculation)
            num_frames: Number of video frames
            batch_size: Batch size

        Returns:
            dict: {
                "noise_pred": Predicted noise tensor,
                "training_target": Target tensor for loss computation,
                "timestep": Current timestep,
            }
        """
        computation_device = latents.device
        height = latents.shape[-2] * vae.upsampling_factor
        width = latents.shape[-1] * vae.upsampling_factor

        # Calculate latent dimensions
        latent_length = (num_frames - 1) // 4 + 1
        latent_height = height // vae.upsampling_factor
        latent_width = width // vae.upsampling_factor
        z_dim = vae.model.z_dim

        # Generate noise
        noise = torch.randn(
            batch_size, z_dim, latent_length, latent_height, latent_width,
            dtype=self.pipe.torch_dtype,
            device=computation_device
        )

        # Sample timestep
        max_timestep_boundary = int(self.max_timestep_boundary * len(self.pipe.scheduler.timesteps))
        min_timestep_boundary = int(self.min_timestep_boundary * len(self.pipe.scheduler.timesteps))
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(
            dtype=self.pipe.torch_dtype, device=computation_device
        )

        # Add noise to latents
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)
        training_target = self.pipe.scheduler.training_target(latents, noise, timestep)

        # Prepare model inputs
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        batch_inputs = {
            "latents": noisy_latents,
            "timestep": timestep,
            "context": context,
            "clip_feature": None,
            "y": None,
            "cfg_scale": 1,
            "cfg_merge": False,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "recompute_num_layers": self.recompute_num_layers,
        }

        # DiT forward
        noise_pred = self.pipe.model_fn(**models, **batch_inputs)

        return {
            "noise_pred": noise_pred,
            "training_target": training_target,
            "timestep": timestep,
        }

    # =========================================================================
    # Step 4: Loss Computation - Calculate training loss
    # =========================================================================
    def step_compute_loss(self, noise_pred, training_target, timestep):
        """Step 4: Loss Computation - Calculate training loss.

        Args:
            noise_pred: Predicted noise from DiT
            training_target: Ground truth target
            timestep: Current timestep for weighting

        Returns:
            Tensor: Scalar loss value
        """
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.pipe.scheduler.training_weight(timestep)
        return loss

    # =========================================================================
    # Main Batch Forward - Orchestrates all steps
    # =========================================================================
    def batch_forward(self, batch_data, vae, text_encoder):
        """Perform batch forward pass with clear step-by-step execution.

        This method orchestrates the four main steps:
        1. VAE Encode
        2. Text Encode
        3. DiT Forward
        4. Loss Computation

        Args:
            batch_data: Dictionary containing batched data
            vae: VAE model
            text_encoder: Text encoder model

        Returns:
            Tensor: Scalar loss value
        """
        videos_list = batch_data.get("video", [])
        prompts = batch_data.get("prompt", [])
        batch_size = len(videos_list)

        if not videos_list:
            raise ValueError("No videos in batch data")
        if not prompts:
            raise ValueError("No prompts in batch data")

        # ========== Step 1: VAE Encode ==========
        with torch.no_grad():
            vae_outputs = self.step_vae_encode(videos_list, vae, tiled=False)
            latents = vae_outputs["latents"]
            num_frames = vae_outputs["num_frames"]

        # ========== Step 2: Text Encode ==========
            context = self.step_text_encode(prompts, text_encoder)

        # ========== Step 3: DiT Forward ==========
        dit_outputs = self.step_dit_forward(
            latents=latents,
            context=context,
            vae=vae,
            num_frames=num_frames,
            batch_size=batch_size,
        )
        noise_pred = dit_outputs["noise_pred"]
        training_target = dit_outputs["training_target"]
        timestep = dit_outputs["timestep"]

        # ========== Step 4: Loss Computation ==========
        loss = self.step_compute_loss(noise_pred, training_target, timestep)

        return loss

    def _find_prompt_embedder_unit_index(self):
        """Find the index of WanVideoUnit_PromptEmbedder in units list."""
        for i, unit in enumerate(self.pipe.units):
            if unit.__class__.__name__ == "WanVideoUnit_PromptEmbedder":
                return i
        return None
    
=======
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    def _get_single_sample_inputs(self, data):
        """Process a single sample and return inputs tuple."""
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            "recompute_num_layers": self.recompute_num_layers,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return (inputs_shared, inputs_posi, inputs_nega)

    def get_pipeline_inputs(self, data):
<<<<<<< HEAD
        """Handle both single and batched inputs.

        Returns:
            tuple: (inputs_shared, inputs_posi, inputs_nega)
            For batched data, inputs_shared contains batch metadata and common config.
        """
=======
        """Handle both single and batched inputs."""
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
        # Check if data is batched (video is a list of lists)
        video = data.get("video", [])
        is_batched = isinstance(video, list) and len(video) > 0 and isinstance(video[0], list)

        if is_batched and self.batch_size > 1:
<<<<<<< HEAD
            # Return batch info with common config in standard tuple format
            inputs_shared = {
                # Batch metadata
                "_batched_data": data,
                "_is_batched": True,
                "_batch_size": len(video),
                # Common training config (same for all samples in batch)
                "cfg_scale": 1,
                "tiled": False,
                "rand_device": self.pipe.device,
                "use_gradient_checkpointing": self.use_gradient_checkpointing,
                "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
                "cfg_merge": False,
                "vace_scale": 1,
                "max_timestep_boundary": self.max_timestep_boundary,
                "min_timestep_boundary": self.min_timestep_boundary,
                "recompute_num_layers": self.recompute_num_layers,
            }
            # prompts are per-sample, will be extracted in forward loop
            inputs_posi = {}  # placeholder, per-sample prompts in _batched_data
            inputs_nega = {}
            return (inputs_shared, inputs_posi, inputs_nega)
        else:
            return self._get_single_sample_inputs(data)

    def forward(self, data, inputs=None, vae=None, text_encoder=None):
        """Main forward method with clear 4-step pipeline.

        Pipeline Steps:
        1. VAE Encode   - videos -> latents
        2. Text Encode  - prompts -> context embeddings
        3. DiT Forward  - noisy latents + context -> noise prediction
        4. Loss Compute - prediction vs target

        Args:
            data: Raw data dict
            inputs: Pre-computed inputs tuple (optional)
            vae: VAE model (required)
            text_encoder: Text encoder model (required)

        Returns:
            Tensor: Scalar loss value
        """
        assert vae is not None, "VAE model is required"
        assert text_encoder is not None, "Text encoder model is required"

        if inputs is None:
            inputs = self.get_pipeline_inputs(data)

        inputs_shared, inputs_posi, inputs_nega = inputs

        # ========== Batch Mode: Step-by-step pipeline ==========
        if inputs_shared.get("_is_batched", False):
            batch_data = inputs_shared["_batched_data"]
            loss = self.batch_forward(batch_data, vae=vae, text_encoder=text_encoder)
            return loss

        # ========== Single-Sample Mode: Use pipeline units ==========
        else:
            inputs = (inputs_shared, inputs_posi, inputs_nega)
=======
            # Return batch info for forward pass
            return {"_batched_data": data, "_is_batched": True}
        else:
            return self._get_single_sample_inputs(data)

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)

        # Handle batched forward pass
        if isinstance(inputs, dict) and inputs.get("_is_batched", False):
            batch_data = inputs["_batched_data"]
            batch_size = len(batch_data.get("video", []))
            total_loss = 0.0

            for i in range(batch_size):
                # Extract single sample from batch
                single_data = {}
                for key, value in batch_data.items():
                    if isinstance(value, list) and len(value) == batch_size:
                        single_data[key] = value[i]
                    else:
                        single_data[key] = value

                # Process single sample
                single_inputs = self._get_single_sample_inputs(single_data)
                single_inputs = self.transfer_data_to_device(single_inputs, self.pipe.device, self.pipe.torch_dtype)

                for unit in self.pipe.units:
                    single_inputs = self.pipe.unit_runner(unit, self.pipe, *single_inputs)

                loss = self.task_to_loss[self.task](self.pipe, *single_inputs)
                total_loss = total_loss + loss

            # Average loss over batch
            return total_loss / batch_size
        else:
            # Original single-sample behavior
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
            inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
            for unit in self.pipe.units:
                inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
            loss = self.task_to_loss[self.task](self.pipe, *inputs)
            return loss


<<<<<<< HEAD
def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
=======
def launch_training_task_with_profiler(
    accelerator,
    dataset,
    model,
    model_logger,
    learning_rate=1e-5,
    weight_decay=1e-2,
    num_workers=1,
    save_steps=None,
    num_epochs=1,
    args=None,
):
    """
    Training task launcher with integrated profiler support.

    This function wraps the standard training loop with PyTorch profiler.
    The profiler is controlled via environment variables or --profile flag:
        - ENABLE_PROFILER: Set to 1 to enable profiling
        - PROFILER_WAIT_STEPS: Steps to wait before profiling (default: 2)
        - PROFILER_WARMUP_STEPS: Warmup steps (default: 2)
        - PROFILER_ACTIVE_STEPS: Active profiling steps (default: 2)
        - PROFILER_SAVE_DIR: Output directory (default: ./profiler_logs)
    """
    from tqdm import tqdm
    import contextlib

    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    # Get batch_size from args
    batch_size = getattr(args, 'batch_size', 1) if args is not None else 1

    # Create DataLoader with proper batch_size support
    if batch_size > 1:
        from common_patches.batch_size_patch import video_collate_fn
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=video_collate_fn,
            num_workers=num_workers
        )
        print(f"[Profiler] Using batch_size={batch_size}")
    else:
        dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)

    # Only move model to GPU if not using FSDP/FSDP2 with CPU initialization
    initialize_model_on_cpu = getattr(args, 'initialize_model_on_cpu', False) if args is not None else False
    trainable_models = getattr(args, 'trainable_models', None) if args is not None else None

    if not initialize_model_on_cpu:
        model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    # When using initialize_model_on_cpu with FSDP2, only trainable_models are managed by FSDP.
    # Non-trainable models (text_encoder, vae, image_encoder) need to be moved to GPU manually.
    if initialize_model_on_cpu and trainable_models is not None:
        trainable_list = [m.strip() for m in trainable_models.split(',')]
        if hasattr(model, 'pipe'):
            pipe = model.pipe
            # Map of model names to their attributes in pipe
            model_attr_map = {
                'dit': 'dit',
                'text_encoder': 'text_encoder',
                'vae': 'vae',
                'image_encoder': 'image_encoder',
                'audio_encoder': 'audio_encoder',
            }
            for model_name, attr_name in model_attr_map.items():
                if model_name not in trainable_list and hasattr(pipe, attr_name):
                    sub_model = getattr(pipe, attr_name)
                    if sub_model is not None:
                        sub_model.to(device=accelerator.device)
                        print(f"[Profiler] Moved non-trainable model '{model_name}' to {accelerator.device}")
            # Update pipe.device so transfer_data_to_device uses the correct device
            if hasattr(pipe, 'device'):
                pipe.device = accelerator.device
                print(f"[Profiler] Updated pipe.device to {accelerator.device}")

    def move_to_device(data, device):
        """Recursively move tensors in data dict to device."""
        if isinstance(data, dict):
            return {k: move_to_device(v, device) for k, v in data.items()}
        elif isinstance(data, torch.Tensor):
            return data.to(device)
        elif isinstance(data, list):
            return [move_to_device(item, device) for item in data]
        elif isinstance(data, tuple):
            return tuple(move_to_device(item, device) for item in data)
        else:
            return data

    # Detect device type and get sync function
    device_type = detect_device_type()
    sync_fn = get_sync_function(device_type)

    # Initialize profiler from environment variables
    profiler_wrapper = profile_from_env()

    # Calculate total steps needed for profiling
    total_profiling_steps = 0
    if profiler_wrapper:
        wait_steps = int(os.getenv('PROFILER_WAIT_STEPS', 2))
        warmup_steps = int(os.getenv('PROFILER_WARMUP_STEPS', 2))
        active_steps = int(os.getenv('PROFILER_ACTIVE_STEPS', 2))
        total_profiling_steps = wait_steps + warmup_steps + active_steps

        print(f"\n{'='*60}")
        print(f"[Profiler] Profiler is ENABLED")
        print(f"[Profiler] Device: {device_type}")
        print(f"[Profiler] Wait steps: {wait_steps}")
        print(f"[Profiler] Warmup steps: {warmup_steps}")
        print(f"[Profiler] Active steps: {active_steps}")
        print(f"[Profiler] Total steps needed: {total_profiling_steps}")
        print(f"[Profiler] Output: {os.getenv('PROFILER_SAVE_DIR', './profiler_logs')}")
        print(f"{'='*60}\n")
    else:
        print("[Profiler] Profiler is DISABLED (set ENABLE_PROFILER=1 or use --profile to enable)")

    # Check if we should exit after profiling
    exit_after_profiling = False
    if args is not None and hasattr(args, 'exit_after_profiling'):
        exit_after_profiling = args.exit_after_profiling
    if exit_after_profiling and profiler_wrapper:
        print(f"[Profiler] Will exit after {total_profiling_steps} steps (exit_after_profiling=True)")

    # Use profiler context if available
    context = profiler_wrapper if profiler_wrapper else contextlib.nullcontext()

    # Track global step for profiling exit
    global_step = 0
    should_exit = False

    with context:
        for epoch_id in range(num_epochs):
            if should_exit:
                break
            print(f"\n[Epoch {epoch_id + 1}/{num_epochs}]")
            for step_id, data in enumerate(tqdm(dataloader, desc="Training")):
                with accelerator.accumulate(model):
                    # Sync GPU before timing (for accurate profiling)
                    sync_fn()

                    optimizer.zero_grad()

                    # Move data to device (accelerate's prepare may not handle custom collate fully)
                    data = move_to_device(data, accelerator.device)

                    if dataset.load_from_cache:
                        loss = model({}, inputs=data)
                    else:
                        loss = model(data)

                    accelerator.backward(loss)
                    optimizer.step()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                    scheduler.step()

                    # Step the profiler (IMPORTANT: must be called after each training step)
                    if profiler_wrapper:
                        profiler_wrapper.step()

                    global_step += 1

                    # Exit after profiling is complete
                    if exit_after_profiling and profiler_wrapper and global_step >= total_profiling_steps:
                        print(f"\n[Profiler] Reached {global_step} steps, exiting as requested...")
                        should_exit = True
                        break

            if save_steps is None and not should_exit:
                model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)

    if profiler_wrapper:
        print(f"\n{'='*60}")
        print(f"[Profiler] Profiling complete!")
        print(f"[Profiler] View results with:")
        print(f"  tensorboard --logdir={os.getenv('PROFILER_SAVE_DIR', './profiler_logs')}")
        print(f"{'='*60}\n")


def wan_parser():
    parser = argparse.ArgumentParser(description="Wan training script with batch_size and optional profiler support.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    # Add batch_size argument (also added by batch_size_patch, but ensure it's here)
    try:
        parser.add_argument("--batch_size", type=int, default=1,
                          help="Batch size per GPU. WARNING: Video training needs huge VRAM!")
    except:
        pass  # Already added by batch_size_patch
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
<<<<<<< HEAD
    parser.add_argument("--batch_size", type=int, default=1,
                          help="Batch size per GPU. WARNING: Video training needs huge VRAM!")
    parser.add_argument("--recompute_num_layers", type=int, default=None,
                          help="Number of layers to apply gradient checkpointing (recompute). Only the first N layers will use recompute. If None, all layers use recompute.")
=======
    parser.add_argument("--skip_models", type=str, default=None, help="Comma-separated list of models to skip loading (e.g., 'image_encoder' to skip image encoder for T2V training).")
    # Note: --recompute_num_layers is added by selective_recompute_patch via add_gradient_config

    # Profiler arguments
    parser.add_argument("--profile", default=False, action="store_true",
                        help="Enable PyTorch profiler for performance analysis.")
    parser.add_argument("--exit_after_profiling", default=False, action="store_true",
                        help="Exit training after profiler completes (useful for quick profiling runs).")
    parser.add_argument("--profiler_wait_steps", type=int, default=2,
                        help="Steps to wait before profiling starts.")
    parser.add_argument("--profiler_warmup_steps", type=int, default=2,
                        help="Warmup steps for profiler.")
    parser.add_argument("--profiler_active_steps", type=int, default=2,
                        help="Active profiling steps.")
    parser.add_argument("--profiler_save_dir", type=str, default="./profiler_logs",
                        help="Directory to save profiler output.")
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
<<<<<<< HEAD
    
    
=======

    # Handle profiler arguments
    if args.profile:
        os.environ["ENABLE_PROFILER"] = "1"
        os.environ["PROFILER_WAIT_STEPS"] = str(args.profiler_wait_steps)
        os.environ["PROFILER_WARMUP_STEPS"] = str(args.profiler_warmup_steps)
        os.environ["PROFILER_ACTIVE_STEPS"] = str(args.profiler_active_steps)
        os.environ["PROFILER_SAVE_DIR"] = args.profiler_save_dir
        # Re-import profiler utilities now that env is set
        from tools.profile_training import (
            detect_device_type,
            get_sync_function,
            ProfilerWrapper,
            profile_from_env,
        )
        PROFILER_ENABLED = True
        print(f"[Profiler] Enabled via --profile flag")
        print(f"[Profiler] Wait={args.profiler_wait_steps}, Warmup={args.profiler_warmup_steps}, Active={args.profiler_active_steps}")
        print(f"[Profiler] Output: {args.profiler_save_dir}")

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    # Print batch_size info
    if args.batch_size > 1:
        print(f"[Info] Using batch_size={args.batch_size}. Make sure you have enough VRAM!")
        print(f"[Info] Recommended: batch_size={args.batch_size}, height={args.height}, width={args.width}, num_frames={args.num_frames}")
<<<<<<< HEAD
    
    
=======

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
<<<<<<< HEAD
    
=======

    # Create device_mesh for FSDP2 sharding of text_encoder
    # This must be done after accelerator is initialized (distributed process group is ready)
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    device_mesh = None
    if torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        # Create a 1D mesh matching the FSDP2 configuration
        # For MUSA backend, use "musa" as device type
        device_type = "musa" if os.getenv("ACCELERATOR_BACKEND", "musa") == "musa" else "cuda"
        device_mesh = torch.distributed.DeviceMesh(device_type, list(range(world_size)))
<<<<<<< HEAD
        print(f"[Info] Created device_mesh for FSDP2: {world_size}_{device_mesh}")
        
=======
        print(f"[Info] Created device_mesh for FSDP2: {device_mesh}")

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
        ),
        special_operator_map={
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
        }
    )
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
<<<<<<< HEAD
        device_mesh=device_mesh,
        batch_size=args.batch_size,
        recompute_num_layers=args.recompute_num_layers,
    )
=======
        batch_size=args.batch_size,
        device_mesh=device_mesh,  # Pass device_mesh for text_encoder FSDP2 sharding
        recompute_num_layers=args.recompute_num_layers,  # Selective gradient checkpointing
        skip_models=args.skip_models,  # Skip loading specified models (e.g., image_encoder)
    )
    # Convert scalar params to 1D for FSDP2 compatibility (must be before accelerator.prepare)
    from musa_patch.wan_video import convert_scalar_params_to_1d
    convert_scalar_params_to_1d(model)
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
<<<<<<< HEAD
    # Import runner to get the patched launch_training_task (if patch was applied)
    from diffsynth.diffusion import runner

    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": runner.launch_training_task,  # Use patched version from runner
        "sft:train": runner.launch_training_task,
        "direct_distill": runner.launch_training_task,
        "direct_distill:train": runner.launch_training_task,
    }
=======

    # Choose launcher based on profiler setting
    if args.profile or os.getenv("ENABLE_PROFILER", "0") == "1":
        # Use custom launcher with profiler support
        launcher_map = {
            "sft:data_process": launch_data_process_task,
            "direct_distill:data_process": launch_data_process_task,
            "sft": launch_training_task_with_profiler,
            "sft:train": launch_training_task_with_profiler,
            "direct_distill": launch_training_task_with_profiler,
            "direct_distill:train": launch_training_task_with_profiler,
        }
    else:
        # Use standard launcher from runner module
        from diffsynth.diffusion import runner as _runner
        launcher_map = {
            "sft:data_process": _runner.launch_data_process_task,
            "direct_distill:data_process": _runner.launch_data_process_task,
            "sft": _runner.launch_training_task,
            "sft:train": _runner.launch_training_task,
            "direct_distill": _runner.launch_training_task,
            "direct_distill:train": _runner.launch_training_task,
        }

    if args.task not in launcher_map:
        print(f"Warning: Unknown task '{args.task}', using default launcher")
        if args.profile or os.getenv("ENABLE_PROFILER", "0") == "1":
            launcher_map[args.task] = launch_training_task_with_profiler
        else:
            from diffsynth.diffusion import runner as _runner
            launcher_map[args.task] = _runner.launch_training_task

>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
