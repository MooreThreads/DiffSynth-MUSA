import torch, os, argparse, accelerate, warnings
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

import diffsynth_musa
from diffsynth_musa.utils.model_flops import (
    wan_text_encoder_flops,
    wan_vae_encode_flops,
)

from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.models.wan_video_dit import AttentionModule, set_to_torch_norm
from diffsynth.diffusion import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_wan_layers(model):
    """Select the Wan T2V blocks, self-attention kernels and output projection."""
    if (model.task not in {"sft", "sft:train"} or model.extra_inputs
            or getattr(model.pipe, "use_unified_sequence_parallel", False)):
        raise ValueError("Wan CP requires plain T2V SFT without conditioning adapters or USP")
    dit = model.pipe.dit
    if any(getattr(dit, flag, False) for flag in (
        "has_image_input", "seperated_timestep",
        "wantodance_enable_global", "wantodance_enable_music_inject", "wantodance_enable_unimodel",
    )):
        raise NotImplementedError("Context parallel currently supports plain Wan T2V only")
    return dit.blocks, [block.self_attn.attn for block in dit.blocks], dit.head


def set_attention_compatibility_mode(model, compatibility_mode):
    """Set the flash-attention path for every Wan attention module."""
    attention_module_count = 0
    for module in model.modules():
        if isinstance(module, AttentionModule):
            module.compatibility_mode = compatibility_mode
            attention_module_count += 1
    print(
        f"[Attention] compatibility_mode={compatibility_mode} "
        f"({attention_module_count} AttentionModule instances)",
        flush=True,
    )


def build_fsdp_plugin_from_environment():
    """Keep BF16 computation and let the launcher select FSDP2 gradient reduction precision."""
    reduce_dtype_name = os.environ.get("DIFFSYNTH_FSDP_REDUCE_DTYPE", "fp32")
    reduce_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(reduce_dtype_name.lower())
    if reduce_dtype is None:
        raise ValueError(
            "DIFFSYNTH_FSDP_REDUCE_DTYPE must be one of: bf16, fp16, fp32; "
            f"got {reduce_dtype_name!r}"
        )
    return accelerate.FullyShardedDataParallelPlugin(
        fsdp_version=2,
        auto_wrap_policy="transformer_based_wrap",
        transformer_cls_names_to_wrap=["DiTBlock"],
        mixed_precision_policy={
            "param_dtype": torch.bfloat16,
            "reduce_dtype": reduce_dtype,
            "output_dtype": torch.bfloat16,
        },
    )


class _DummyTokenizer:
    """Minimal tokenizer stub that returns random token IDs + attention mask.
    Used when --skip_pretrained_weights is set and no --tokenizer_path is given,
    so the training loop can run without downloading any model files."""

    def __init__(self, vocab_size=256384, seq_len=512):
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def __call__(self, texts, return_mask=False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        batch = len(texts)
        ids = torch.randint(1, self.vocab_size, (batch, self.seq_len))
        mask = torch.ones(batch, self.seq_len, dtype=torch.long)
        # Mark first token as BOS-like (id=1) for realism
        ids[:, 0] = 1
        if return_mask:
            return ids, mask
        return ids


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
        batch_size=1,
        recompute_num_layers=None,
        skip_pretrained_weights=False,
        model_arch="1.3b",
        compatibility_mode=False,
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True

        self.batch_size = batch_size

        # Load models
        if skip_pretrained_weights:
            # Architecture configs extracted from diffsynth/configs/model_configs.py
            # Each entry: (dit_kwargs, needs_image_encoder, vae_class_override)
            _WAN_DIT_ARCHS = {
                # Wan2.1-T2V-1.3B
                "1.3b": dict(dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096,
                             out_dim=16, num_heads=12, num_layers=30, eps=1e-06,
                             has_image_input=False, patch_size=[1, 2, 2], in_dim=16),
                # Wan2.1-T2V-14B
                "14b": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                            out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                            has_image_input=False, patch_size=[1, 2, 2], in_dim=16),
                # Wan2.1-I2V-14B-480P / Wan2.1-I2V-14B-720P
                "14b-i2v": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                has_image_input=True, patch_size=[1, 2, 2], in_dim=36),
                # Wan2.1-Fun-1.3B-InP
                "1.3b-fun-inp": dict(dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096,
                                     out_dim=16, num_heads=12, num_layers=30, eps=1e-06,
                                     has_image_input=True, patch_size=[1, 2, 2], in_dim=36),
                # Wan2.1-Fun-1.3B-Control
                "1.3b-fun-ctrl": dict(dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096,
                                      out_dim=16, num_heads=12, num_layers=30, eps=1e-06,
                                      has_image_input=True, patch_size=[1, 2, 2], in_dim=48),
                # Wan2.1-Fun-14B-InP
                "14b-fun-inp": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                    out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                    has_image_input=True, patch_size=[1, 2, 2], in_dim=36),
                # Wan2.1-Fun-14B-Control
                "14b-fun-ctrl": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                     out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                     has_image_input=True, patch_size=[1, 2, 2], in_dim=48),
                # Wan2.1-Fun-V1.1-1.3B-InP
                "1.3b-fun-v1.1-inp": dict(dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096,
                                           out_dim=16, num_heads=12, num_layers=30, eps=1e-06,
                                           has_image_input=True, patch_size=[1, 2, 2], in_dim=36),
                # Wan2.1-Fun-V1.1-1.3B-Control
                "1.3b-fun-v1.1-ctrl": dict(dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096,
                                           out_dim=16, num_heads=12, num_layers=30, eps=1e-06,
                                           has_image_input=True, patch_size=[1, 2, 2], in_dim=48,
                                           has_ref_conv=True),
                # Wan2.1-Fun-V1.1-1.3B-Control-Camera
                "1.3b-fun-v1.1-cam": dict(dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096,
                                          out_dim=16, num_heads=12, num_layers=30, eps=1e-06,
                                          has_image_input=True, patch_size=[1, 2, 2], in_dim=32,
                                          has_ref_conv=False, add_control_adapter=True, in_dim_control_adapter=24),
                # Wan2.1-Fun-V1.1-14B-InP / Wan2.2-Animate-14B
                "14b-fun-v1.1-inp": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                         out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                         has_image_input=True, patch_size=[1, 2, 2], in_dim=36),
                # Wan2.1-Fun-V1.1-14B-Control
                "14b-fun-v1.1-ctrl": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                          out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                          has_image_input=True, patch_size=[1, 2, 2], in_dim=48,
                                          has_ref_conv=True),
                # Wan2.1-Fun-V1.1-14B-Control-Camera
                "14b-fun-v1.1-cam": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                         out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                         has_image_input=True, patch_size=[1, 2, 2], in_dim=32,
                                         has_ref_conv=False, add_control_adapter=True, in_dim_control_adapter=24),
                # Wan2.1-FLF2V-14B-720P
                "14b-flf2v": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                  out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                  has_image_input=True, patch_size=[1, 2, 2], in_dim=36,
                                  has_image_pos_emb=True),
                # Wan2.2-T2V-A14B / Wan2.2-T2V-A14B (same arch as 14b)
                "14b-wan2.2": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                   out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                   has_image_input=False, patch_size=[1, 2, 2], in_dim=16),
                # Wan2.2-I2V-A14B
                "14b-i2v-wan2.2": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                       out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                       has_image_input=False, patch_size=[1, 2, 2], in_dim=36,
                                       require_clip_embedding=False),
                # Wan2.2-Fun-A14B-Control
                "14b-fun-wan2.2-ctrl": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                            out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                            has_image_input=False, patch_size=[1, 2, 2], in_dim=52,
                                            has_ref_conv=True, require_clip_embedding=False),
                # Wan2.2-Fun-A14B-Control-Camera
                "14b-fun-wan2.2-cam": dict(dim=5120, ffn_dim=13824, freq_dim=256, text_dim=4096,
                                           out_dim=16, num_heads=40, num_layers=40, eps=1e-06,
                                           has_image_input=False, patch_size=[1, 2, 2], in_dim=36,
                                           has_ref_conv=False, add_control_adapter=True,
                                           in_dim_control_adapter=24, require_clip_embedding=False),
                # Wan2.2-TI2V-5B
                "5b-ti2v": dict(dim=3072, ffn_dim=14336, freq_dim=256, text_dim=4096,
                                out_dim=48, num_heads=24, num_layers=30, eps=1e-06,
                                has_image_input=False, patch_size=[1, 2, 2], in_dim=48,
                                seperated_timestep=True, require_clip_embedding=False,
                                require_vae_embedding=False, fuse_vae_embedding_in_latents=True),
            }
            dit_kwargs = _WAN_DIT_ARCHS.get(model_arch)
            if dit_kwargs is None:
                raise ValueError(f"Unknown model_arch '{model_arch}'. Choose from: {sorted(_WAN_DIT_ARCHS.keys())}")

            has_image_input = dit_kwargs.get("has_image_input", False)

            print(f"[Skip Pretrained Weights] Initializing '{model_arch}' models with random weights")
            self.pipe = WanVideoPipeline(device=device, torch_dtype=torch.bfloat16)
            from diffsynth.models.wan_video_dit import WanModel as WanDiT
            from diffsynth.models.wan_video_text_encoder import WanTextEncoder
            from diffsynth.models.wan_video_vae import WanVideoVAE, WanVideoVAE38
            self.pipe.dit = WanDiT(**dit_kwargs).to(dtype=torch.bfloat16, device=device)
            self.pipe.text_encoder = WanTextEncoder().to(dtype=torch.bfloat16, device=device)
            # Wan2.2-TI2V-5B uses WanVideoVAE38
            if "ti2v" in model_arch:
                self.pipe.vae = WanVideoVAE38().to(dtype=torch.bfloat16, device=device)
            else:
                self.pipe.vae = WanVideoVAE().to(dtype=torch.bfloat16, device=device)
            # I2V models need image_encoder
            if has_image_input:
                from diffsynth.models.wan_video_image_encoder import WanImageEncoder
                self.pipe.image_encoder = WanImageEncoder().to(dtype=torch.bfloat16, device=device)
            # Tokenizer: use --tokenizer_path if provided, otherwise a minimal stub
            if tokenizer_path is not None:
                from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer
                self.pipe.tokenizer = HuggingfaceTokenizer(name=tokenizer_path, seq_len=512, clean='whitespace')
            else:
                print("[Skip Pretrained Weights] No --tokenizer_path provided; using dummy tokenizer")
                self.pipe.tokenizer = _DummyTokenizer()
            self.pipe.height_division_factor = self.pipe.vae.upsampling_factor * 2
            self.pipe.width_division_factor = self.pipe.vae.upsampling_factor * 2
        else:
            model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
            tokenizer_config = ModelConfig(tokenizer_path) if tokenizer_path is not None else ModelConfig(os.path.join(os.path.dirname(model_configs[-1].path), "google/umt5-xxl/"))
            audio_processor_config = self.parse_path_or_model_id(audio_processor_path)
            self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config)
        set_to_torch_norm([self.pipe.dit])
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        set_attention_compatibility_mode(self.pipe, compatibility_mode)


        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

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
        self.recompute_num_layers = recompute_num_layers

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

    # =========================================================================
    # Step 1: VAE Encode - Encode videos to latents
    # =========================================================================
    @staticmethod
    def _get_text_encoder_first_block_param_group(text_encoder):
        if text_encoder is None or not hasattr(text_encoder, "_get_fsdp_state"):
            return None
        if not hasattr(text_encoder, "blocks") or len(text_encoder.blocks) == 0:
            return None
        first_block = text_encoder.blocks[0]
        if not hasattr(first_block, "_get_fsdp_state"):
            return None

        # FSDP normally performs this initialization in root_pre_forward. It
        # must be complete before using the same internal forward-prefetch path.
        text_encoder._get_fsdp_state()._lazy_init()
        return first_block._get_fsdp_state()._fsdp_param_group

    def step_vae_encode(
        self,
        videos_list,
        vae,
        tiled=False,
        first_frames=None,
    ):
        """Step 1: VAE Encode - Encode videos to latent space.

        Optionally also encode first-frame images for I2V training (y tensor).

        Args:
            videos_list: List of video frame lists (each video is a list of PIL.Images)
            vae: VAE model
            tiled: Whether to use tiled encoding
            first_frames: Optional list of PIL.Images (first frames for I2V y tensor)

        Returns:
            dict: {
                "latents": Tensor of shape (batch_size, C, T, H_latent, W_latent),
                "height": Original height,
                "width": Original width,
                "num_frames": Number of frames,
                "y": Optional y tensor for I2V conditioning,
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

        is_image_batch = all(len(video) == 1 for video in videos_list)
        if is_image_batch and not tiled:
            # WanVideoVAE.encode loops over the list and runs the VAE once per
            # sample. For images, combine [C, 1, H, W] samples into one
            # [B, C, 1, H, W] tensor and encode the full batch at once.
            video_batch = torch.stack(preprocessed_videos, dim=0)
            latents = vae.single_encode(video_batch, device=vae_device)
        else:
            # Preserve the original per-sample behavior for multi-frame videos
            # and tiled encoding.
            latents = vae.encode(preprocessed_videos, device=vae_device, tiled=tiled)
        latents = latents.to(dtype=self.pipe.torch_dtype, device=vae_device)

        result = {
            "latents": latents,
            "height": height,
            "width": width,
            "num_frames": num_frames,
        }

        # I2V: Encode first-frame images to y tensor if needed
        if first_frames is not None and self.pipe.dit is not None and getattr(self.pipe.dit, 'require_vae_embedding', False):
            y_list = []
            for img in first_frames:
                img_resized = img.resize((width, height))
                image_tensor = self.pipe.preprocess_image(img_resized).to(dtype=vae_dtype, device=vae_device)
                # Construct VAE input: first frame + zeros for remaining frames
                vae_input = torch.concat([
                    image_tensor.transpose(0, 1),
                    torch.zeros(3, num_frames - 1, height, width, dtype=vae_dtype, device=vae_device)
                ], dim=1)

                # Create temporal mask: first frame is 1, rest are 0
                msk = torch.ones(1, num_frames, height // 8, width // 8, device=vae_device)
                msk[:, 1:] = 0
                msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
                msk = msk.view(1, msk.shape[1] // 4, 4, height // 8, width // 8)
                msk = msk.transpose(1, 2)[0]

                # Encode through VAE
                y_enc = vae.encode([vae_input], device=vae_device, tiled=tiled)[0]
                y_enc = y_enc.to(dtype=self.pipe.torch_dtype)
                y_enc = torch.concat([msk, y_enc])
                y_enc = y_enc.unsqueeze(0)
                y_enc = y_enc.to(dtype=self.pipe.torch_dtype, device=vae_device)
                y_list.append(y_enc)

            result["y"] = torch.cat(y_list, dim=0)

        # Both encodes are frozen forward passes; account for every invocation.
        self._mfu_vae_flops = wan_vae_encode_flops(
            vae, len(videos_list), num_frames, height, width
        )
        if "y" in result:
            self._mfu_vae_flops += wan_vae_encode_flops(
                vae, len(first_frames), num_frames, height, width
            )

        return result

    # =========================================================================
    # Step 2: Text Encode - Encode prompts to embeddings
    # =========================================================================
    def step_text_encode(self, prompts, text_encoder, tokenized=None):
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

        # Tokenize on CPU unless precomputed tokens are provided by the caller.
        if tokenized is None:
            ids, mask = self.pipe.tokenizer(
                prompts, return_mask=True, add_special_tokens=True
            )
        else:
            ids, mask = tokenized

        # Avoid running the frozen text encoder over trailing padding. Restore
        # the original length afterwards to keep the DiT input shape stable.
        original_seq_len = ids.shape[1]
        seq_lens = mask.gt(0).sum(dim=1).long()
        max_seq_len = int(seq_lens.max().item())
        ids = ids[:, :max_seq_len]
        mask = mask[:, :max_seq_len]
        self._mfu_text_flops = wan_text_encoder_flops(
            text_encoder, ids.shape[0], ids.shape[1]
        )

        # Load text encoder to device
        self.pipe.load_models_to_device(["text_encoder"])

        # Move tokens to text encoder device
        text_encoder_device = next(text_encoder.parameters()).device
        ids = ids.to(text_encoder_device)
        mask = mask.to(text_encoder_device)

        # Encode
        prompt_embs = text_encoder(ids, mask)

        seq_lens = seq_lens.tolist()
        # Zero out padding positions
        for i, v in enumerate(seq_lens):
            prompt_embs[i, v:] = 0
        if max_seq_len < original_seq_len:
            prompt_embs = torch.nn.functional.pad(
                prompt_embs, (0, 0, 0, original_seq_len - max_seq_len)
            )

        # Convert to DiT dtype
        if self.pipe.dit is not None:
            dit_dtype = next(self.pipe.dit.parameters()).dtype
            prompt_embs = prompt_embs.to(dtype=dit_dtype)

        return prompt_embs

    # =========================================================================
    # Step 2b: Image Encode (optional, for I2V) - Encode images to CLIP features
    # =========================================================================
    def step_image_encode(self, images_list, image_encoder, height, width):
        """Step 2b: Image Encode - Encode first-frame images to CLIP features.

        This is an optional step for I2V (Image-to-Video) training.
        Returns None if image_encoder is not available or no images provided.

        Args:
            images_list: List of PIL.Images (first frames)
            image_encoder: Image encoder model (or None for T2V mode)
            height: Target height for preprocessing
            width: Target width for preprocessing

        Returns:
            Tensor or None: CLIP features of shape (batch_size, seq_len, 1280)
        """
        if image_encoder is None or not images_list:
            return None

        # Check if the DiT requires CLIP embedding
        if self.pipe.dit is not None and not getattr(self.pipe.dit, 'require_clip_embedding', False):
            return None

        # Preprocess images: resize and normalize
        image_tensors = []
        for img in images_list:
            img_resized = img.resize((width, height))
            img_tensor = self.pipe.preprocess_image(img_resized)
            image_tensors.append(img_tensor)

        # Stack into batch
        image_batch = torch.cat(image_tensors, dim=0)
        image_encoder_device = next(image_encoder.parameters()).device
        image_batch = image_batch.to(device=image_encoder_device)

        # Encode through CLIP vision transformer
        clip_feature = image_encoder.encode_image([image_batch])

        # Convert to DiT dtype
        if self.pipe.dit is not None:
            dit_dtype = next(self.pipe.dit.parameters()).dtype
            clip_feature = clip_feature.to(dtype=dit_dtype)

        return clip_feature

    # =========================================================================
    # Step 3: DiT Forward - Diffusion transformer forward pass
    # =========================================================================
    def step_dit_forward(self, latents, context, vae, num_frames, batch_size, clip_feature=None, y=None):
        """Step 3: DiT Forward - Run diffusion transformer forward pass.

        Args:
            latents: VAE encoded latents (batch_size, C, T, H, W)
            context: Text embeddings (batch_size, seq_len, hidden_dim)
            vae: VAE model (for dimension calculation)
            num_frames: Number of video frames
            batch_size: Batch size
            clip_feature: Optional CLIP image features for I2V (batch_size, seq_len, 1280)
            y: Optional VAE image embedding for I2V (batch_size, C, T, H, W)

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
            "clip_feature": clip_feature,
            "y": y,
            "cfg_scale": 1,
            "cfg_merge": False,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "recompute_num_layers": self.recompute_num_layers,
        }

        # DiT forward
        dit_model = self.pipe.dit
        patch_size = tuple(dit_model.patch_size)
        latent_grid = tuple(int(size) // int(patch) for size, patch in zip(latents.shape[-3:], patch_size))
        self._mfu_batch_size = int(latents.shape[0])
        self._mfu_sequence_length = latent_grid[0] * latent_grid[1] * latent_grid[2]
        self._mfu_context_length = int(context.shape[1])
        if getattr(dit_model, "has_image_input", False) and clip_feature is not None:
            self._mfu_context_length += int(clip_feature.shape[1])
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
    def batch_forward(self, batch_data, vae, text_encoder, image_encoder=None):
        """Perform batch forward pass with clear step-by-step execution.

        This method orchestrates the steps:
        1. VAE Encode (videos + optional first-frame images for I2V)
        2. Text Encode
        2b. Image Encode (optional, for I2V)
        3. DiT Forward
        4. Loss Computation

        Args:
            batch_data: Dictionary containing batched data
            vae: VAE model
            text_encoder: Text encoder model
            image_encoder: Optional image encoder model (None for T2V mode)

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

        # Determine if I2V mode: based on extra_inputs containing "input_image"
        first_frames = None
        is_i2v = "input_image" in self.extra_inputs
        if is_i2v:
            first_frames = [video[0] for video in videos_list]

        # ========== Step 1: VAE Encode ==========
        with torch.no_grad():
            vae_outputs = self.step_vae_encode(
                videos_list,
                vae,
                tiled=False,
                first_frames=first_frames,
            )
            latents = vae_outputs["latents"]
            num_frames = vae_outputs["num_frames"]
            y = vae_outputs.get("y", None)

        # ========== Step 2: Text Encode ==========
        # Start text-encoder AllGather after VAE so it overlaps only with CPU
        # tokenization below, not VAE conv kernels.
        text_param_group = self._get_text_encoder_first_block_param_group(text_encoder)
        if text_param_group is not None:
            from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
                FSDPParamGroup,
            )

            FSDPParamGroup._prefetch_unshard(text_param_group, "forward")

        with torch.no_grad():
            context = self.step_text_encode(prompts, text_encoder)

        # ========== Step 2b: Image Encode (I2V only) ==========
        clip_feature = None
        if is_i2v and first_frames is not None:
            with torch.no_grad():
                height = vae_outputs["height"]
                width = vae_outputs["width"]
                clip_feature = self.step_image_encode(first_frames, image_encoder, height, width)

        # ========== Step 3: DiT Forward ==========
        dit_outputs = self.step_dit_forward(
            latents=latents,
            context=context,
            vae=vae,
            num_frames=num_frames,
            batch_size=batch_size,
            clip_feature=clip_feature,
            y=y,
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
        """Handle both single and batched inputs.

        Returns:
            tuple: (inputs_shared, inputs_posi, inputs_nega)
            For batched data, inputs_shared contains batch metadata and common config.
        """
        # Check if data is batched (video is a list of lists)
        video = data.get("video", [])
        if isinstance(video, list) and not isinstance(video[0], list):
            video = [video]
            data["video"] = video
        is_batched = isinstance(video, list) and isinstance(video[0], list)

        if is_batched:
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

    def forward(self, data, inputs=None, vae=None, text_encoder=None, image_encoder=None):
        # Cache mode: vae/text_encoder are None, pre-computed data is passed via inputs
        if inputs is None:
            assert vae is not None, "VAE model is required"
            assert text_encoder is not None, "Text encoder model is required"

        # ========== Data Process: pipeline units only (VAE + text encoder), no DiT ==========
        if self.task.endswith(":data_process"):
            if getattr(self.pipe, 'text_encoder', None) is None:
                self.pipe.text_encoder = text_encoder
            if image_encoder is not None and getattr(self.pipe, 'image_encoder', None) is None:
                self.pipe.image_encoder = image_encoder

            # Sync pipe.device to where models actually live so pipeline units
            # move tokens/inputs to the correct device.
            self.pipe.device = next(text_encoder.parameters()).device

            inputs = self._get_single_sample_inputs(data)
            inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
            for unit in self.pipe.units:
                inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
            return inputs

        if inputs is None:
            inputs = self.get_pipeline_inputs(data)

        inputs_shared, inputs_posi, inputs_nega = inputs

        # Inject training config for cache mode (.pth lacks these keys)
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

        # ========== Training: full pipeline with DiT ==========
        if inputs_shared.get("_is_batched", False):
            batch_data = inputs_shared["_batched_data"]
            loss = self.batch_forward(batch_data, vae=vae, text_encoder=text_encoder, image_encoder=image_encoder)
            return loss
        else:
            _restore_text_encoder = False
            if text_encoder is not None and getattr(self.pipe, 'text_encoder', None) is None:
                self.pipe.text_encoder = text_encoder
                _restore_text_encoder = True

            _restore_image_encoder = False
            if image_encoder is not None and getattr(self.pipe, 'image_encoder', None) is None:
                self.pipe.image_encoder = image_encoder
                _restore_image_encoder = True

            inputs = (inputs_shared, inputs_posi, inputs_nega)
            inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)

            for unit in self.pipe.units:
                inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)

            loss = self.task_to_loss[self.task](self.pipe, *inputs)

            if _restore_text_encoder:
                self.pipe.text_encoder = None
            if _restore_image_encoder:
                self.pipe.image_encoder = None

            return loss


def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--skip_pretrained_weights", default=False, action="store_true", help="Skip loading pretrained weights and use randomly initialized models (for benchmarking training performance without downloading models).")
    parser.add_argument("--model_arch", type=str, default="1.3b",
                        help="Model architecture to use with --skip_pretrained_weights. "
                             "Options: 1.3b, 14b, 14b-i2v, 1.3b-fun-inp, 1.3b-fun-ctrl, "
                             "14b-fun-inp, 14b-fun-ctrl, 1.3b-fun-v1.1-inp, 1.3b-fun-v1.1-ctrl, "
                             "1.3b-fun-v1.1-cam, 14b-fun-v1.1-inp, 14b-fun-v1.1-ctrl, 14b-fun-v1.1-cam, "
                             "14b-flf2v, 14b-wan2.2, 14b-i2v-wan2.2, 14b-fun-wan2.2-ctrl, "
                             "14b-fun-wan2.2-cam, 5b-ti2v")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    parser.add_argument("--batch_size", type=int, default=1,
                          help="Batch size per GPU. WARNING: Video training needs huge VRAM!")
    parser.add_argument("--recompute_num_layers", type=int, default=None,
                          help="Number of layers to apply gradient checkpointing (recompute). Only the first N layers will use recompute. If None, all layers use recompute.")
    parser.add_argument("--compatibility_mode", action="store_true",
                          help="Use the compatibility path in flash_attention.")
    parser.add_argument("--enable_hybrid_checkpoint", default=False, action="store_true",
                          help="Apply hybrid selective activation checkpointing and CPU offload to all DiT blocks.")
    parser.add_argument("--enable_profiling", default=False, action="store_true",
                          help="Enable full training-loop profiling.")
    parser.add_argument("--text_encoder_execution", choices=("compiled", "compiled_no_index_asserts"), default="compiled",
                          help="Frozen text encoder execution. Compiled keeps MUSA T5 relative-position lookups eager; compiled_no_index_asserts compiles the entire encoder with automatic index bounds checks disabled.")
    parser.add_argument("--log_interval", type=int, default=1,
                          help="Log loss every N optimizer steps.")
    parser.add_argument("--log_with", type=str, default="tensorboard",
                          help="Accelerator tracker backend: tensorboard, wandb, or none.")
    parser.add_argument("--warmup_steps", type=int, default=0,
                          help="Number of optimizer steps for linear lr warmup. 0 = no warmup.")
    parser.add_argument("--max_train_steps", type=int, default=None,
                          help="Stop training after this many optimizer steps. None = train for all epochs.")
    parser.add_argument("--max_grad_norm", type=float, default=None,
                          help="Max gradient norm for clipping. None = no clipping.")
    parser.add_argument("--seed", type=int, default=42,
                          help="Random seed for reproducibility.")
    parser.add_argument("--deterministic", action="store_true",
                          help="Enable deterministic algorithms.")
    parser.add_argument("--reshard_grad_accumulation", default=False, action="store_true",
                          help="Use set_requires_all_reduce instead of set_requires_gradient_sync in Accelerator.no_sync (for FSDP2).")
    return parser


if __name__ == "__main__":
    if False:
        import debugpy
        base_port = 5001
        rank = int(os.getenv("RANK"))
        debugpy.listen(("0.0.0.0", base_port + rank))
        print("Waiting for debugger to attach...", os.getpid())
        debugpy.wait_for_client()

    parser = wan_parser()
    args = parser.parse_args()

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        print("[Determinism] ENABLED", flush=True)

    # Seed FIRST, before any random operation (model init, data loading, etc.)
    if args.seed is not None:
        from accelerate.utils import set_seed
        set_seed(args.seed)
        print(f"[Seed] Setting random seed to {args.seed} for reproducibility")

    # Print batch_size info
    if args.batch_size > 1:
        print(f"[Info] Using batch_size={args.batch_size}. Make sure you have enough VRAM!")
        print(f"[Info] Recommended: batch_size={args.batch_size}, height={args.height}, width={args.width}, num_frames={args.num_frames}")

    # Derive log_dir from output_path so user doesn't need to specify separately
    os.makedirs(args.output_path, exist_ok=True)

    # Build Accelerator with tracker support (Method 2: accelerator.log)
    log_with = args.log_with if args.log_with.lower() != "none" else None
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with=log_with,
        project_dir=args.output_path,
        fsdp_plugin=build_fsdp_plugin_from_environment(),
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )

    if accelerator.is_fsdp2:
        policy = accelerator.state.fsdp_plugin.mixed_precision_policy
        accelerator.print(
            f"[FSDP2] mixed precision: param_dtype={policy.param_dtype}, "
            f"reduce_dtype={policy.reduce_dtype}, output_dtype={policy.output_dtype}",
            flush=True,
        )

    # Create DeviceMesh for manual FSDP2 sharding of text_encoder/image_encoder
    # This is independent of accelerator's distributed backend (FSDP, DeepSpeed, etc.)
    if torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        num_nodes = world_size // local_world_size
        device_type = "musa" if diffsynth_musa.IS_MUSA else "cuda"

        if num_nodes > 1:
            # HSDP: 2D mesh — shard within node, replicate across nodes
            mesh = torch.distributed.DeviceMesh(
                device_type,
                torch.arange(world_size).reshape(num_nodes, local_world_size),
                mesh_dim_names=("replicate", "shard"),
            )
            args.device_mesh = mesh
            print(f"[Info] device_mesh: {mesh.mesh.shape}, HSDP=yes")
        else:
            # 单机: 1D mesh, full shard
            mesh = torch.distributed.DeviceMesh(
                device_type, list(range(world_size))
            )
            args.device_mesh = mesh
            print(f"[Info] device_mesh: {mesh.mesh.shape}, HSDP=no")

    else:
        args.device_mesh = None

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
    deepspeed_plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    disable_zero3_model_init = (
        deepspeed_plugin is not None
        and deepspeed_plugin.zero_stage == 3
        and not deepspeed_plugin.zero3_init_flag
    )
    if disable_zero3_model_init:
        from transformers.integrations import unset_hf_deepspeed_config
        unset_hf_deepspeed_config()
    try:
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
            batch_size=args.batch_size,
            recompute_num_layers=args.recompute_num_layers,
            skip_pretrained_weights=args.skip_pretrained_weights,
            model_arch=args.model_arch,
            compatibility_mode=args.compatibility_mode,
        )
    finally:
        if disable_zero3_model_init:
            deepspeed_plugin.set_deepspeed_weakref()

    diffsynth_musa.apply_ulysses(model, accelerator, get_wan_layers)

    model_logger = ModelLogger(
        os.path.join(args.output_path, "models"),
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
    # Import runner to get the patched launch_training_task (if patch was applied)
    from diffsynth.diffusion import runner

    launcher_map = {
        "sft:data_process": runner.launch_data_process_task,
        "direct_distill:data_process": runner.launch_data_process_task,
        "sft": runner.launch_training_task,
        "sft:train": runner.launch_training_task,
        "direct_distill": runner.launch_training_task,
        "direct_distill:train": runner.launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
