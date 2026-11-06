import torch, os, argparse, accelerate, warnings, time
import numpy as np
from PIL import Image
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

import diffsynth_musa

# Apply RLinf-specific patches before importing pipeline/loss
from diffsynth_musa.diffsynth.pipelines.wan_video_rlinf import apply_wan_video_rlinf
from diffsynth_musa.diffsynth.models.model_loader_rlinf import apply_model_loader_rlinf
apply_model_loader_rlinf()
apply_wan_video_rlinf()

from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion import DiffusionTrainingModule, ModelLogger, FlowMatchSFTLoss
from diffsynth.diffusion.parsers import add_general_config, add_video_size_config
from diffsynth.models.wan_video_dit import set_to_torch_norm

from diffsynth_musa.diffsynth.core.data.rlinf_dataset import RLinfNpyDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class WanRLinfTrainingModule(DiffusionTrainingModule):
    """Training module for RLinf Wan2.2-TI2V-5B world model.

    Key differences from the standard WanTrainingModule:
      - No text encoder (context is action-based via action_mlp1/action_mlp2)
      - No image encoder (require_clip_embedding=False)
      - Five-frame conditioning (first 2 latent positions are context)
      - Masked MSE loss (only on predicted frame positions)
      - Uses RLinfNpyDataset with rgb.npy + actions.npy data
    """

    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        lora_rank=32,
        lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        context_noise_sigma=0.0,
        static_video_prob=0.0,
        recompute_num_layers=None,
        init_action_mlp=False,
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn(
                "Gradient checkpointing is detected as disabled. "
                "To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing."
            )
            use_gradient_checkpointing = True

        # Load models
        model_configs = self.parse_model_configs(
            model_paths, model_id_with_origin_paths, offload_models=offload_models, device=device
        )
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
        )
        set_to_torch_norm([self.pipe.dit])

        # The RLinf TI2V-5B model has no text encoder — set to None
        # so the pipeline units (PromptEmbedder) skip text encoding.
        if self.pipe.text_encoder is not None:
            del self.pipe.text_encoder
        self.pipe.text_encoder = None

        # No image encoder for TI2V-5B
        if hasattr(self.pipe, 'image_encoder') and self.pipe.image_encoder is not None:
            del self.pipe.image_encoder
        self.pipe.image_encoder = None

        # Reinitialize action_mlp weights if loading from a checkpoint without them
        # (e.g., the original Wan2.2-TI2V-5B which lacks action_mlp1/action_mlp2).
        # When init_action_mlp=True, always reinitialize with Xavier uniform.
        # When init_action_mlp=False, only reinitialize if weights contain NaN/Inf.
        if hasattr(self.pipe.dit, 'action_mlp1'):
            self._reinit_action_mlp('action_mlp1', force=init_action_mlp)
        if hasattr(self.pipe.dit, 'action_mlp2'):
            self._reinit_action_mlp('action_mlp2', force=init_action_mlp)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=lora_checkpoint,
            task=task,
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.context_noise_sigma = context_noise_sigma
        self.static_video_prob = static_video_prob
        self.recompute_num_layers = recompute_num_layers
        self.task = task

    def _reinit_action_mlp(self, mlp_name, force=False):
        """Reinitialize an action_mlp module's Linear weights.

        When loading from a checkpoint that lacks action_mlp keys (e.g., the
        original Wan2.2-TI2V-5B), strict=False leaves these weights at their
        default PyTorch initialization. This method detects that and reinitializes
        them with Xavier uniform initialization (matching the original RLinf code).

        Args:
            mlp_name: 'action_mlp1' or 'action_mlp2'
            force: If True, always reinitialize regardless of current weight values.
                   Set this when loading the original Wan2.2-TI2V-5B model.
        """
        mlp = getattr(self.pipe.dit, mlp_name, None)
        if mlp is None:
            return

        need_init = False
        if force:
            need_init = True
            print(f"    {mlp_name}: force reinitializing (--init_action_mlp=True)")
        else:
            # Check for NaN/Inf (from model_manager.py approach)
            for m in mlp:
                if isinstance(m, torch.nn.Linear):
                    if torch.isnan(m.weight).any() or torch.isinf(m.weight).any():
                        need_init = True
                        break
                    if m.bias is not None and (torch.isnan(m.bias).any() or torch.isinf(m.bias).any()):
                        need_init = True
                        break

        if need_init:
            print(f"    {mlp_name}: reinitializing weights with Xavier uniform")
            for m in mlp:
                if isinstance(m, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        torch.nn.init.zeros_(m.bias)
        else:
            print(f"    {mlp_name}: weights loaded from checkpoint, keeping original values")

    def _get_single_sample_inputs(self, data):
        """Process a single sample and return inputs tuple."""
        inputs_posi = {}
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
            # RLinf-specific
            "idx": data.get("idx", None),
        }

        # Handle extra inputs (input_image, reference_image, etc.)
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                # Optionally add noise to the context frame for augmentation
                if self.context_noise_sigma > 0:
                    img_arr = np.array(data["video"][0]).astype(np.float32)
                    noise = np.random.normal(0, self.context_noise_sigma, img_arr.shape)
                    img_noisy = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
                    inputs_shared["input_image"] = Image.fromarray(img_noisy)
                else:
                    inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input in ("reference_image", "vace_reference_image"):
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                if extra_input in data:
                    inputs_shared[extra_input] = data[extra_input]

        return (inputs_shared, inputs_posi, inputs_nega)

    def forward(self, data, inputs=None, vae=None, text_encoder=None, image_encoder=None):
        # ========== Data Process: pipeline units only (VAE), no DiT ==========
        if self.task.endswith(":data_process"):
            if vae is not None and getattr(self.pipe, 'vae', None) is None:
                self.pipe.vae = vae

            # Sync pipe.device
            if vae is not None:
                self.pipe.device = next(vae.parameters()).device

            inputs = self._get_single_sample_inputs(data)
            inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
            for unit in self.pipe.units:
                inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
            return inputs

        # ========== Static video augmentation ==========
        if self.training and self.static_video_prob > 0 and np.random.rand() < self.static_video_prob:
            first_frame = data["video"][0]
            data["video"] = [first_frame] * len(data["video"])
            if "action" in data:
                data["action"] = torch.zeros_like(data["action"])
                data["action"][:, -1] = -1  # gripper state = -1

        if inputs is None:
            inputs = self._get_single_sample_inputs(data)

        inputs_shared, inputs_posi, inputs_nega = inputs

        # Inject training config (for cache mode where .pth lacks these keys)
        inputs_shared.setdefault("cfg_scale", 1)
        inputs_shared.setdefault("cfg_merge", False)
        inputs_shared.setdefault("tiled", False)
        inputs_shared.setdefault("vace_scale", 1)
        inputs_shared.setdefault("rand_device", self.pipe.device)
        inputs_shared.setdefault("max_timestep_boundary", self.max_timestep_boundary)
        inputs_shared.setdefault("min_timestep_boundary", self.min_timestep_boundary)
        inputs_shared.setdefault("use_gradient_checkpointing", self.use_gradient_checkpointing)
        inputs_shared.setdefault("use_gradient_checkpointing_offload", self.use_gradient_checkpointing_offload)
        inputs_shared.setdefault("recompute_num_layers", self.recompute_num_layers)

        # Initialize timing defaults
        self._vae_fwd_time = 0.0
        self._text_enc_fwd_time = 0.0
        self._dit_fwd_start_time = time.time()

        # Restore temporarily detached models
        _restore_vae = False
        if vae is not None and getattr(self.pipe, 'vae', None) is None:
            self.pipe.vae = vae
            _restore_vae = True

        inputs = (inputs_shared, inputs_posi, inputs_nega)

        _t0 = time.time()
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        self._transfer_time = time.time() - _t0

        # Run pipeline units (VAE encoding, etc.)
        _t1 = time.time()
        for unit in self.pipe.units:
            unit_name = unit.__class__.__name__
            if "InputVideoEmbedder" in unit_name or "ImageEmbedderVAE" in unit_name:
                self._vae_fwd_start_time = time.time()
            elif "PromptEmbedder" in unit_name:
                self._text_enc_fwd_start_time = time.time()
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
            if "InputVideoEmbedder" in unit_name or "ImageEmbedderVAE" in unit_name:
                self._vae_fwd_time = time.time() - self._vae_fwd_start_time
            elif "PromptEmbedder" in unit_name:
                self._text_enc_fwd_time = time.time() - self._text_enc_fwd_start_time
        self._units_time = time.time() - _t1

        # DiT forward + loss (uses flow_match_sft_loss_rlinf via patched FlowMatchSFTLoss)
        # Re-unpack inputs after pipeline units (units may add/modify keys)
        inputs_shared_final, inputs_posi_final, inputs_nega_final = inputs
        self._dit_fwd_start_time = time.time()
        merged_inputs = {**inputs_shared_final, **inputs_posi_final}
        loss = FlowMatchSFTLoss(self.pipe, **merged_inputs)
        self._loss_time = time.time() - self._dit_fwd_start_time

        # Cleanup
        if _restore_vae:
            self.pipe.vae = None

        return loss


def rlinf_parser():
    parser = argparse.ArgumentParser(description="RLinf Wan2.2-TI2V-5B training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0,
                        help="Max timestep boundary as fraction of total timesteps.")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0,
                        help="Min timestep boundary as fraction of total timesteps.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true",
                        help="Whether to initialize models on CPU.")
    parser.add_argument("--recompute_num_layers", type=int, default=None,
                        help="Number of layers to apply gradient checkpointing (recompute). "
                             "Only the first N layers will use recompute. If None, all layers use recompute.")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size per GPU. WARNING: Video training needs huge VRAM!")
    parser.add_argument("--log_interval", type=int, default=1,
                        help="Log loss every N optimizer steps.")
    parser.add_argument("--log_with", type=str, default="tensorboard",
                        help="Accelerator tracker backend: tensorboard, wandb, or none.")
    parser.add_argument("--warmup_steps", type=int, default=0,
                        help="Number of optimizer steps for linear lr warmup. 0 = no warmup.")
    parser.add_argument("--max_grad_norm", type=float, default=None,
                        help="Max gradient norm for clipping. None = no clipping.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--reshard_grad_accumulation", default=False, action="store_true",
                        help="Use set_requires_all_reduce in Accelerator.no_sync (for FSDP2).")
    # RLinf-specific arguments
    parser.add_argument("--context_noise_sigma", type=float, default=0.0,
                        help="Sigma of Gaussian noise added to the context frame (0 = disabled).")
    parser.add_argument("--static_video_prob", type=float, default=0.0,
                        help="Probability of replacing a sample with a static video (action=0).")
    parser.add_argument("--val_interval", type=int, default=5,
                        help="Validation interval in epochs.")
    parser.add_argument("--val_dataset_base_path", type=str, default=None,
                        help="Path to validation dataset. If None, no validation is performed.")
    parser.add_argument("--init_action_mlp", default=False, action="store_true",
                        help="Force reinitialize action_mlp1/action_mlp2 weights with Xavier uniform. "
                             "Use this when loading the original Wan2.2-TI2V-5B model (without action_mlp).")
    return parser


if __name__ == "__main__":
    parser = rlinf_parser()
    args = parser.parse_args()

    # Seed FIRST, before any random operation
    if args.seed is not None:
        from accelerate.utils import set_seed
        set_seed(args.seed)
        print(f"[Seed] Setting random seed to {args.seed} for reproducibility")

    # Derive log_dir from output_path
    args.log_dir = os.path.join(args.output_path, "logs")
    os.makedirs(args.log_dir, exist_ok=True)

    # Build Accelerator with tracker support
    log_with = args.log_with if args.log_with.lower() != "none" else None
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with=log_with,
        project_dir=args.log_dir,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(
            find_unused_parameters=args.find_unused_parameters
        )],
    )

    # Create DeviceMesh for manual FSDP2 sharding
    if torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        num_nodes = world_size // local_world_size
        device_type = "musa" if diffsynth_musa.IS_MUSA else "cuda"

        if num_nodes > 1:
            mesh = torch.distributed.DeviceMesh(
                device_type,
                torch.arange(world_size).reshape(num_nodes, local_world_size),
                mesh_dim_names=("replicate", "shard"),
            )
            args.device_mesh = mesh
            print(f"[Info] device_mesh: {mesh.mesh.shape}, HSDP=yes")
        else:
            mesh = torch.distributed.DeviceMesh(
                device_type, list(range(world_size))
            )
            args.device_mesh = mesh
            print(f"[Info] device_mesh: {mesh.mesh.shape}, HSDP=no")
    else:
        args.device_mesh = None

    # ---------- Dataset ----------
    # Training dataset (base_path points directly to step_X/seed_X/ structure)
    dataset = RLinfNpyDataset(
        base_path=args.dataset_base_path,
        repeat=args.dataset_repeat,
        num_frames=args.num_frames,
    )

    # Validation dataset (optional)
    val_dataset = None
    if args.val_dataset_base_path is not None:
        val_data_path = os.path.join(args.val_dataset_base_path, "val_data")
        val_dataset = RLinfNpyDataset(
            base_path=val_data_path,
            repeat=1,
            num_frames=args.num_frames,
        )

    # ---------- Model ----------
    model = WanRLinfTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        context_noise_sigma=args.context_noise_sigma,
        static_video_prob=args.static_video_prob,
        recompute_num_layers=args.recompute_num_layers,
        init_action_mlp=args.init_action_mlp,
    )

    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )

    # Import runner to get the patched launch_training_task
    from diffsynth.diffusion import runner

    launcher_map = {
        "sft:data_process": runner.launch_data_process_task,
        "sft": runner.launch_training_task,
        "sft:train": runner.launch_training_task,
    }
    launcher = launcher_map.get(args.task)
    if launcher is None:
        raise ValueError(f"Unknown task '{args.task}'. Supported: {list(launcher_map.keys())}")
    launcher(accelerator, dataset, model, model_logger, args=args)
