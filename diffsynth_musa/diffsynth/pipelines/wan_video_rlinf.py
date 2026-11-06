"""
RLinf TI2V-5B pipeline patches.

Extends the base wan_video patches with action injection, 5-frame conditioning,
and TI2V-specific training loss for Wan2.2-TI2V-5B world model fine-tuning.

Design: This module reuses model_fn_wan_video_patched from wan_video.py for all
non-TI2V paths (standard models, sliding window, LongCat, s2v). For TI2V models
(detected via hasattr(dit, 'TI2V2')), it implements the full forward with action
injection at three points: cross-attention context, modulation via time embedding,
and separated timestep.
"""

import numpy as np
import torch
from typing import Optional
from einops import rearrange
import diffsynth
from diffsynth.pipelines.wan_video import (
    WanMotionControllerModel, VaceWanModel, MotWanModel,
    WanAnimateAdapter, TeaCache, LongCatVideoTransformer3DModel,
    TemporalTiler_BCTHW, model_fn_longcat_video, model_fn_wans2v,
    gradient_checkpoint_forward,
)
from diffsynth_musa.diffsynth.models.wan_video_dit import sinusoidal_embedding_1d_patched as sinusoidal_embedding_1d
from diffsynth_musa.diffsynth.models.wan_video_dit_rlinf import WanModel
from .wan_video import model_fn_wan_video_patched


# =============================================================================
# 1. model_fn_wan_video_rlinf
# =============================================================================

def model_fn_wan_video_rlinf(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    motion_bucket_id = None,
    vace: VaceWanModel = None,
    vap: MotWanModel = None,
    animate_adapter: WanAnimateAdapter = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    clip_feature: torch.Tensor = None,
    y: Optional[torch.Tensor] = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    audio_embeds: torch.Tensor = None,
    motion_latents: torch.Tensor = None,
    s2v_pose_latents: torch.Tensor = None,
    vap_hidden_state = None,
    input_image4 = None,
    action = None,
    idx = None,
    bs_1 = False,
    longcat_video = None,
    control_camera_latents_input = None,
    pose_latents: Optional[torch.Tensor] = None,
    face_pixel_values = None,
    vap_clip_feature = None,
    vace_reference_image = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    use_recompute: bool = False,
    recompute_num_layers: Optional[int] = None,
    fuse_vae_embedding_in_latents: bool = True,
    cfg_merge: bool = False,
    tea_cache: Optional[TeaCache] = None,
    use_unified_sequence_parallel: bool = False,
    control_video = None,
    framewise_decoding: bool = False,
    tiled: bool = False,
    tile_size = None,
    tile_stride = None,
    input_image = None,
    end_image = None,
    **kwargs  # Accept any additional parameters
):
    """RLinf-specific model forward with action conditioning.

    Ported from diffsynth-studio-rlinf/diffsynth/pipelines/wan_video_new.py
    model_fn_wan_video_new TI2V2/bs_1/five_frame_condition path.
    """
    # Keep the RLinf action-conditioned path local, but delegate ordinary Wan
    # forwards to the shared upstream-compatible wrapper. This prevents this
    # file from becoming another copy of model_fn_wan_video.
    is_ti2v = any(getattr(dit, name, False) for name in ("TI2V1", "TI2V2", "TI2V3", "I2V"))
    if not is_ti2v and action is None and input_image4 is None:
        base_kwargs = {
            name: value for name, value in locals().items()
            if name not in {"dit", "action", "input_image4", "idx", "bs_1", "longcat_video", "control_video", "framewise_decoding", "tiled", "tile_size", "tile_stride", "input_image", "end_image", "kwargs", "is_ti2v"}
        }
        base_kwargs.update(kwargs)
        return model_fn_wan_video_patched(**base_kwargs)

    # Dtype alignment is needed by the RLinf action path as well as the base
    # wrapper, because action tensors are consumed by local MLPs below.
    model_dtype = next(dit.parameters()).dtype
    if latents is not None and latents.dtype != model_dtype:
        latents = latents.to(dtype=model_dtype)
    if action is not None and isinstance(action, torch.Tensor) and action.dtype != model_dtype:
        action = action.to(dtype=model_dtype)
    if context is not None and isinstance(context, torch.Tensor) and context.dtype != model_dtype:
        context = context.to(dtype=model_dtype)

    # Handle case where context might be wrapped in a dict (from patched encode_prompt)
    if isinstance(context, dict) and 'context' in context:
        context = context['context']
    elif isinstance(context, dict):
        batch_size = latents.shape[0]
        dim = dit.dim if hasattr(dit, 'dim') else 3072
        context = torch.zeros(batch_size, 0, dim, dtype=model_dtype, device=latents.device)

    x = latents

    # =========================================================================
    # Step 1: Action MLP1 → cross-attention context (TI2V1/TI2V2/I2V)
    # =========================================================================
    action_raw = action.clone() if action is not None and isinstance(action, torch.Tensor) else action
    if action is not None and (dit.TI2V2 or dit.TI2V1 or getattr(dit, 'I2V', False)):
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)
        action = action.to(dtype=model_dtype, device=x.device)
        if action.dim() == 2:
            action = action.unsqueeze(0)  # [1, T, 7]
        action_emb1 = dit.action_mlp1(action)  # [B, T, dim]
        if context is not None and context.shape[1] > 0:
            context = torch.cat([context, action_emb1], dim=1)
        else:
            context = action_emb1

    # =========================================================================
    # Step 2: Image embedding (not used in RLinf but keep for compatibility)
    # =========================================================================
    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)
    if clip_feature is not None and dit.require_clip_embedding:
        clip_embdding = dit.img_emb(clip_feature)
        if context is not None and context.shape[1] > 0:
            context = torch.cat([clip_embdding, context], dim=1)
        else:
            context = clip_embdding

    # =========================================================================
    # Step 3: Patchify (Conv3d: in_dim → dim)
    # =========================================================================
    x = dit.patchify(x, control_camera_latents_input)
    f, h, w = x.shape[2:]  # temporal, spatial dims after patchify

    # =========================================================================
    # Step 4: Action MLP2 → modulation (TI2V2/TI2V3)
    # =========================================================================
    action_emb2 = None
    if action_raw is not None and (dit.TI2V2 or dit.TI2V3):
        action = action_raw
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)
        action = action.to(dtype=model_dtype, device=x.device)

        if bs_1:
            # bs_1 path: prepend 3 copies of first action, then reshape to [f_latent, 7*4]
            action = torch.cat([action[0:1].repeat(3, 1), action], dim=0)
            action = action.reshape(f, -1)  # [f, 28]
            action_emb2 = dit.action_mlp2(action)  # [f, dim]
        else:
            # Batched path
            if action.dim() == 2:
                action = action.unsqueeze(0)
            B, T, D = action.shape
            first = action[:, 0:1, :].repeat(1, 3, 1)  # [B, 3, D]
            action = torch.cat([first, action], dim=1)  # [B, T+3, D]
            B, T4, D4 = action.shape
            action = action.reshape(B, T4 // 4, D4 * 4)  # [B, f, 28]
            action_emb2 = dit.action_mlp2(action)  # [B, f, dim]

    # =========================================================================
    # Step 5: Separated timestep + action injection
    # =========================================================================
    # spatial_per_frame = h_patch * w_patch (spatial tokens per frame after patchify)
    spatial_per_frame = h * w

    if dit.seperated_timestep and fuse_vae_embedding_in_latents and getattr(dit, 'five_frame_condition', False):
        # Five-frame conditioning: first 2 latent frames are context (t=0), rest are prediction
        timestep_expanded = torch.concat([
            torch.zeros((2, spatial_per_frame), dtype=model_dtype, device=latents.device),
            torch.ones((f - 2, spatial_per_frame), dtype=model_dtype, device=latents.device) * timestep
        ]).flatten()
        t = dit.time_embedding(
            sinusoidal_embedding_1d(dit.freq_dim, timestep_expanded).to(model_dtype).unsqueeze(0))

        if action_emb2 is not None and (dit.TI2V2 or dit.TI2V3):
            # Expand action_emb2 to match per-position t: [1, f, dim] → [1, f*spatial_per_frame, dim]
            if bs_1:
                action_emb2 = action_emb2.unsqueeze(0)  # [1, f, dim]
            action_emb2 = action_emb2.unsqueeze(2).repeat(1, 1, spatial_per_frame, 1).flatten(1, 2)
            t = t + action_emb2

        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))

    elif dit.seperated_timestep and fuse_vae_embedding_in_latents and getattr(dit, 'one_frame_condition', False):
        # One-frame conditioning (deprecated)
        timestep_expanded = torch.concat([
            torch.zeros((1, spatial_per_frame), dtype=model_dtype, device=latents.device),
            torch.ones((f - 1, spatial_per_frame), dtype=model_dtype, device=latents.device) * timestep
        ]).flatten()
        t = dit.time_embedding(
            sinusoidal_embedding_1d(dit.freq_dim, timestep_expanded).to(model_dtype).unsqueeze(0))

        if action_emb2 is not None and (dit.TI2V2 or dit.TI2V3):
            if bs_1:
                action_emb2 = action_emb2.unsqueeze(0)
            action_emb2 = action_emb2.unsqueeze(2).repeat(1, 1, spatial_per_frame, 1).flatten(1, 2)
            t = t + action_emb2

        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(model_dtype))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    # Motion Controller
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))

    # Context embedding (RLinf doesn't use text_embedding)
    if context is not None and hasattr(dit, 'text_embedding'):
        context = dit.text_embedding(context)
    elif context is None:
        batch_size = x.shape[0]
        context = torch.zeros(batch_size, 0, dit.dim, dtype=model_dtype, device=x.device)

    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # Animate
    if pose_latents is not None and face_pixel_values is not None:
        x, motion_vec = animate_adapter.after_patch_embedding(x, pose_latents, face_pixel_values)

    # Rearrange to tokens
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()

    # Reference image
    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1)
        f += 1

    # Freqs
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    # TeaCache
    tea_cache_update = False
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)

    if vace_context is not None:
        vace_hints = vace(
            x, vace_context, context, t_mod, freqs,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )

    # USP setup
    pad_shape = 0
    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                              get_sequence_parallel_world_size,
                                              get_sp_group)
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]

    # Block loop
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        num_blocks = len(dit.blocks)
        if recompute_num_layers is not None:
            recompute_layers = min(recompute_num_layers, num_blocks)
        else:
            recompute_layers = num_blocks

        for block_id, block in enumerate(dit.blocks):
            use_recompute = block_id < recompute_layers

            if vap is not None and block_id in vap.mot_layers_mapping:
                def create_custom_forward_vap(block, vap):
                    def custom_forward(*inputs):
                        return vap(block, *inputs)
                    return custom_forward
                if use_recompute and use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x, x_vap = torch.utils.checkpoint.checkpoint(
                            create_custom_forward_vap(block, vap),
                            x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id,
                            use_reentrant=False,
                        )
                elif use_recompute and use_gradient_checkpointing:
                    x, x_vap = torch.utils.checkpoint.checkpoint(
                        create_custom_forward_vap(block, vap),
                        x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id,
                        use_reentrant=False,
                    )
                else:
                    x, x_vap = vap(block, x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id)
            else:
                x = gradient_checkpoint_forward(
                    block,
                    use_recompute and use_gradient_checkpointing,
                    use_recompute and use_gradient_checkpointing_offload,
                    x, context, t_mod, freqs,
                )

            # VACE
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel:
                    if dist.is_initialized() and dist.get_world_size() > 1:
                        current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
                        current_vace_hint = torch.nn.functional.pad(current_vace_hint, (0, 0, 0, chunks[0].shape[1] - current_vace_hint.shape[1]), value=0)
                x = x + current_vace_hint * vace_scale

            # Animate
            if animate_adapter is not None and block_id in animate_adapter.animate_layers_mapping:
                x = animate_adapter.after_attn(block_id, x, motion_vec)

    # VAP
    if vap is not None:
        x_vap = vap(x_vap, context_vap, t_mod_vap, freqs_vap)
        x = x + x_vap

    # USP pad removal
    if use_unified_sequence_parallel:
        if pad_shape > 0:
            x = x[:, :-pad_shape]

    # Head + Unpatchify
    x = dit.head(x, t)
    x = dit.unpatchify(x, (f, h, w))
    return x


# =============================================================================
# 2. image_embedder_fused_process_rlinf
# =============================================================================

def image_embedder_fused_process_rlinf(self, pipe, input_image, latents, height, width, tiled, tile_size, tile_stride, input_image4=None):
    """
    Process 5-frame context for RLinf: input_image (1 frame) + input_image4 (4 frames).
    These 5 frames are encoded by VAE and placed in the first 2 latent positions.
    """
    if input_image4 is None:
        # Fallback to standard processing (1 frame only)
        from .wan_video import image_embedder_fused_process
        return image_embedder_fused_process(self, pipe, input_image, latents, height, width, tiled, tile_size, tile_stride)

    vae_dtype = next(pipe.vae.parameters()).dtype
    device = pipe.device

    # Combine input_image + input_image4 for 5 total frames
    input_images5 = [input_image] + input_image4

    # Encode 5 frames → 2 latent temporal positions
    input_video5 = pipe.preprocess_video(input_images5, torch_dtype=vae_dtype)
    z = pipe.vae.encode(input_video5, device=device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
    z = z.to(dtype=pipe.torch_dtype, device=device)

    # Place in latents[:, :, 0:2]
    latents[:, :, 0:2] = z

    # Store second frame for the denoising loop (frame 1 reset)
    pipe._rlinf_second_frame_latents = z[:, :, 1:2].clone()

    return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z[:, :, 0:1]}


# =============================================================================
# 3. flow_match_sft_loss_rlinf — TI2V-specific training loss
# =============================================================================

def flow_match_sft_loss_rlinf(pipe, **inputs):
    """
    TI2V-aware training loss. Extends FlowMatchSFTLoss with:
    - Five-frame conditioning (frame 0 clean, frame 1 small noise)
    - Masked MSE loss (only on predicted frame positions)
    Falls back to standard FlowMatchSFTLoss for non-TI2V models.
    """
    if "lora" in inputs:
        pipe.clear_lora(verbose=0)
        pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

    dit = pipe.dit
    is_tiv2 = hasattr(dit, 'TI2V2')

    # --- Five-frame conditioning ---
    if is_tiv2 and (dit.TI2V1 or dit.TI2V2 or dit.TI2V3) and getattr(dit, 'five_frame_condition', False):
        # Frame 0: clean (no noise)
        inputs["latents"][:, :, 0:1] = inputs["input_latents"][:, :, 0:1]

        # Frame 1: small noise only
        rand_idx = torch.tensor([max(0, len(pipe.scheduler.timesteps) - 50)])
        small_timestep = pipe.scheduler.timesteps[rand_idx].to(dtype=pipe.torch_dtype, device=pipe.device)
        context_frames_input = inputs["input_latents"][:, :, 1:2]
        context_frames_noise = noise[:, :, 1:2]
        context_frames_noisy = pipe.scheduler.add_noise(context_frames_input, context_frames_noise, small_timestep)
        inputs["latents"][:, :, 1:2] = context_frames_noisy

    elif "first_frame_latents" in inputs:
        # Standard first-frame conditioning (non-TI2V)
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]

    # --- Model forward ---
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # --- Masked loss ---
    if is_tiv2 and (dit.TI2V1 or dit.TI2V2 or dit.TI2V3):
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float(), reduction='none')
        mask = torch.zeros_like(loss)
        mask[:, :, -2:] = 1.0
        loss = (loss * mask).sum() / mask.sum()
    else:
        if "first_frame_latents" in inputs:
            noise_pred = noise_pred[:, :, 1:]
            training_target = training_target[:, :, 1:]
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())

    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


# =============================================================================
# 4. apply_wan_video_rlinf — Monkey-patch registration
# =============================================================================

def apply_wan_video_rlinf():
    from diffsynth.pipelines.wan_video import (
        WanVideoUnit_ImageEmbedderFused, WanVideoPipeline, WanVideoUnit_PromptEmbedder,
        WanVideoUnit_FunReference,
    )

    # Replace model_fn (the base patch already set this; we override with rlinf version)
    diffsynth.pipelines.wan_video.model_fn_wan_video = model_fn_wan_video_rlinf

    # Patch PromptEmbedder to skip encoding when text_encoder is None (RLinf doesn't use text)
    _orig_encode_prompt = WanVideoUnit_PromptEmbedder.encode_prompt
    def _patched_encode_prompt(self, pipe, prompt):
        # Match original rlinf behavior: when text_encoder is None (RLinf),
        # return empty dict so no context tensor enters the model_fn.
        # model_fn_wan_video_rlinf will receive context=None and replace
        # it entirely with action_mlp1 output.
        if pipe.text_encoder is None:
            return {}
        return _orig_encode_prompt(self, pipe, prompt)
    WanVideoUnit_PromptEmbedder.encode_prompt = _patched_encode_prompt

    # Patch ImageEmbedderFused for 5-frame condition
    WanVideoUnit_ImageEmbedderFused.process = image_embedder_fused_process_rlinf
    # input_params is an instance attribute set in __init__, so we patch __init__
    # to also include input_image4
    _orig_init = WanVideoUnit_ImageEmbedderFused.__init__
    def _patched_init(self):
        _orig_init(self)
        if "input_image4" not in self.input_params:
            self.input_params = self.input_params + ("input_image4",)
    WanVideoUnit_ImageEmbedderFused.__init__ = _patched_init

    # Patch WanVideoPipeline.__call__ to handle RLinf-specific parameters
    # We inject action, bs_1, idx into model_fn call
    _orig_call = WanVideoPipeline.__call__
    def _patched_call(self, input_image4=None, action=None, bs_1=None, idx=None, **kwargs):
        # Store input_image4 separately for ImageEmbedderFused
        self._rlinf_input_image4 = input_image4
        self._rlinf_second_frame_latents = None
        # Convert idx to tensor if it's a numpy array
        if idx is not None and isinstance(idx, np.ndarray):
            idx = torch.from_numpy(idx).to(dtype=torch.long, device=self.device)

        # Monkey-patch the model_fn temporarily to inject RLinf params
        _pipeline_model_fn = self.model_fn
        def _model_fn_with_rlinf_params(**model_kwargs):
            # Add RLinf-specific parameters
            if action is not None:
                model_kwargs['action'] = action.to(device=self.device) if isinstance(action, torch.Tensor) else action
            if bs_1 is not None:
                model_kwargs['bs_1'] = bs_1
            if idx is not None:
                model_kwargs['idx'] = idx
            if input_image4 is not None:
                model_kwargs['input_image4'] = input_image4
            return _pipeline_model_fn(**model_kwargs)

        # Temporarily replace model_fn
        self.model_fn = _model_fn_with_rlinf_params

        # Patch scheduler.step to also reset frame 1 for 5-frame conditioning
        _orig_scheduler_step = self.scheduler.step
        _rlinf_pipe = self
        def _patched_scheduler_step(*args, **kwargs):
            result = _orig_scheduler_step(*args, **kwargs)
            # Reset second context frame for 5-frame conditioning
            if _rlinf_pipe._rlinf_second_frame_latents is not None:
                result[:, :, 1:2] = _rlinf_pipe._rlinf_second_frame_latents
            return result
        self.scheduler.step = _patched_scheduler_step

        try:
            result = _orig_call(self, **kwargs)
        finally:
            # Restore original model_fn, scheduler step, and clean up
            self.model_fn = _pipeline_model_fn
            self.scheduler.step = _orig_scheduler_step
            self._rlinf_input_image4 = None
            self._rlinf_second_frame_latents = None
        # Wrap in list so pipe(**kwargs)[0] returns the frame list
        return result
    WanVideoPipeline.__call__ = _patched_call

    # Patch the ImageEmbedderFused to read input_image4 from pipeline if available
    _orig_process = WanVideoUnit_ImageEmbedderFused.process
    def _patched_process_with_pipeline_attr(self, pipe, input_image, latents, height, width, tiled, tile_size, tile_stride, input_image4=None):
        # If input_image4 is not provided, check if pipeline has it stored
        if input_image4 is None and hasattr(pipe, '_rlinf_input_image4'):
            input_image4 = pipe._rlinf_input_image4
        return image_embedder_fused_process_rlinf(self, pipe, input_image, latents, height, width, tiled, tile_size, tile_stride, input_image4)
    WanVideoUnit_ImageEmbedderFused.process = _patched_process_with_pipeline_attr

    # Patch WanVideoUnit_FunReference.process to fix VAE dtype mismatch
    # When accelerate FSDP2 mixed_precision != "no", model params are upcast to fp32,
    # but VAE (detached before FSDP wrapping) stays in its original dtype (bf16).
    # preprocess_video() may return tensors in a different dtype than the VAE expects.
    _orig_fun_ref_process = WanVideoUnit_FunReference.process
    def _patched_fun_ref_process(self, pipe, reference_image, height, width):
        if reference_image is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        reference_image = reference_image.resize((width, height))
        reference_latents = pipe.preprocess_video([reference_image])
        # Cast reference_latents to match VAE's parameter dtype to avoid dtype mismatch
        if hasattr(pipe, 'vae') and pipe.vae is not None:
            vae_dtype = next(pipe.vae.parameters()).dtype
            reference_latents = reference_latents.to(dtype=vae_dtype)
        reference_latents = pipe.vae.encode(reference_latents, device=pipe.device)
        reference_latents = reference_latents.to(dtype=pipe.torch_dtype)
        if pipe.image_encoder is None:
            return {"reference_latents": reference_latents}
        clip_feature = pipe.preprocess_image(reference_image)
        clip_feature = pipe.image_encoder.encode_image([clip_feature])
        return {"reference_latents": reference_latents, "clip_feature": clip_feature}
    WanVideoUnit_FunReference.process = _patched_fun_ref_process

    # Patch training loss for TI2V — must patch both module-level bindings
    # because `from diffsynth.diffusion import FlowMatchSFTLoss` captures
    # the attribute from diffsynth.diffusion, not diffsynth.diffusion.loss.
    diffsynth.diffusion.loss.FlowMatchSFTLoss = flow_match_sft_loss_rlinf
    diffsynth.diffusion.FlowMatchSFTLoss = flow_match_sft_loss_rlinf
