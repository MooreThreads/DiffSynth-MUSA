import torch
from einops import rearrange
import diffsynth
from diffsynth.pipelines.wan_video import (
    WanModel, WanMotionControllerModel, VaceWanModel, MotWanModel,
    WanAnimateAdapter, TeaCache, LongCatVideoTransformer3DModel,
    TemporalTiler_BCTHW, model_fn_longcat_video, model_fn_wans2v,
    gradient_checkpoint_forward,
)
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d

def input_video_embedder_process_patched(self, pipe, input_video, noise, tiled, tile_size, tile_stride, vace_reference_image, framewise_decoding=False):
    if input_video is None:
        return {"latents": noise}

    pipe.load_models_to_device(self.onload_model_names)

    # Get VAE's dtype to ensure input tensor matches model dtype
    vae_dtype = next(pipe.vae.parameters()).dtype

    # Pass dtype to preprocess_video
    input_video = pipe.preprocess_video(input_video, torch_dtype=vae_dtype)
    if framewise_decoding:
        input_video = pipe.vae.encode_framewise(input_video, device=pipe.device)
    else:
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

def noise_initializer_process_patched(self, pipe, height, width, num_frames, seed, rand_device, vace_reference_image):
    length = (num_frames - 1) // 4 + 1
    if vace_reference_image is not None:
        f = len(vace_reference_image) if isinstance(vace_reference_image, list) else 1
        length += f
    if pipe.vae:
        shape = (1, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
    else:
        shape = (1, pipe.vae_model_z_dim, length, height // pipe.vae_upsampling_factor, width // pipe.vae_upsampling_factor)
    noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
    if vace_reference_image is not None:
        noise = torch.concat((noise[:, :, -f:], noise[:, :, :-f]), dim=2)
    return {"noise": noise}
def model_fn_wan_video_patched(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    vace: VaceWanModel = None,
    vap: MotWanModel = None,
    animate_adapter: WanAnimateAdapter = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    clip_feature: torch.Tensor = None,
    y: torch.Tensor = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    audio_embeds: torch.Tensor = None,
    motion_latents: torch.Tensor = None,
    s2v_pose_latents: torch.Tensor = None,
    vap_hidden_state = None,
    vap_clip_feature = None,
    context_vap = None,
    drop_motion_frames: bool = True,
    tea_cache: TeaCache = None,
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: torch.Tensor = None,
    pose_latents=None,
    face_pixel_values=None,
    longcat_latents=None,
    sliding_window_size: int = None,
    sliding_window_stride: int = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    fuse_vae_embedding_in_latents: bool = False,
    recompute_num_layers: int = None,
    **kwargs,
):
    # =========================================================================
    # Dtype Conversion: Ensure all inputs dtype matches model dtype
    # =========================================================================
    model_dtype = next(dit.parameters()).dtype
    if latents is not None and latents.dtype != model_dtype:
        latents = latents.to(dtype=model_dtype)
    if y is not None and y.dtype != model_dtype:
        y = y.to(dtype=model_dtype)
    if context is not None and context.dtype != model_dtype:
        context = context.to(dtype=model_dtype)

    # =========================================================================
    # Original model_fn_wan_video logic
    # =========================================================================

    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = dict(
            dit=dit,
            motion_controller=motion_controller,
            vace=vace,
            latents=latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            vace_context=vace_context,
            vace_scale=vace_scale,
            tea_cache=tea_cache,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
            motion_bucket_id=motion_bucket_id,
        )
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video_patched,
            sliding_window_size, sliding_window_stride,
            latents.device, latents.dtype,
            model_kwargs=model_kwargs,
            tensor_names=["latents", "y"],
            batch_size=2 if cfg_merge else 1
        )

    # LongCat-Video
    if isinstance(dit, LongCatVideoTransformer3DModel):
        return model_fn_longcat_video(
            dit=dit,
            latents=latents,
            timestep=timestep,
            context=context,
            longcat_latents=longcat_latents,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )

    # wan2.2 s2v
    if audio_embeds is not None:
        return model_fn_wans2v(
            dit=dit,
            latents=latents,
            timestep=timestep,
            context=context,
            audio_embeds=audio_embeds,
            motion_latents=motion_latents,
            s2v_pose_latents=s2v_pose_latents,
            drop_motion_frames=drop_motion_frames,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
        )

    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)

    # Timestep
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        timestep = torch.concat([
            torch.zeros((1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
            torch.ones((latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
        ]).flatten()
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(model_dtype).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(model_dtype))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    # Motion Controller
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))
    context = dit.text_embedding(context)

    x = latents
    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # Image Embedding
    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)
    if clip_feature is not None and dit.require_clip_embedding:
        clip_embdding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embdding, context], dim=1)

    # Camera control
    x = dit.patchify(x, control_camera_latents_input)

    # Animate
    if pose_latents is not None and face_pixel_values is not None:
        x, motion_vec = animate_adapter.after_patch_embedding(x, pose_latents, face_pixel_values)

    # Patchify
    f, h, w = x.shape[2:]
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()

    # Reference image
    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1)
        f += 1

    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    # VAP
    if vap is not None:
        # hidden state
        x_vap = vap_hidden_state
        x_vap = vap.patchify(x_vap)
        x_vap = rearrange(x_vap, 'b c f h w -> b (f h w) c').contiguous()
        # Timestep
        clean_timestep = torch.ones(timestep.shape, device=timestep.device).to(timestep.dtype)
        t = vap.time_embedding(sinusoidal_embedding_1d(vap.freq_dim, clean_timestep).to(model_dtype))
        t_mod_vap = vap.time_projection(t).unflatten(1, (6, vap.dim))

        # rope
        freqs_vap = vap.compute_freqs_mot(f,h,w).to(x.device)

        # context
        vap_clip_embedding = vap.img_emb(vap_clip_feature)
        context_vap = vap.text_embedding(context_vap)
        context_vap = torch.cat([vap_clip_embedding, context_vap], dim=1)

    # TeaCache
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)
    else:
        tea_cache_update = False

    if vace_context is not None:
        vace_hints = vace(
            x, vace_context, context, t_mod, freqs,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload
        )

    # blocks
    pad_shape = 0
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        def create_custom_forward_vap(block, vap):
            def custom_forward(*inputs):
                return vap(block, *inputs)
            return custom_forward

        # Determine which layers should use gradient checkpointing
        # If recompute_num_layers is set, only first N layers use recompute
        # If recompute_num_layers is None, all layers use recompute (original behavior)
        num_blocks = len(dit.blocks)
        if recompute_num_layers is not None:
            recompute_layers = min(recompute_num_layers, num_blocks)
        else:
            recompute_layers = num_blocks  # All layers use recompute

        for block_id, block in enumerate(dit.blocks):
            # Determine if this block should use gradient checkpointing
            use_recompute_for_this_block = block_id < recompute_layers

            # Block
            if vap is not None and block_id in vap.mot_layers_mapping:
                if use_recompute_for_this_block and use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x, x_vap = torch.utils.checkpoint.checkpoint(
                            create_custom_forward_vap(block, vap),
                            x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id,
                            use_reentrant=False
                        )
                elif use_recompute_for_this_block and use_gradient_checkpointing:
                    x, x_vap = torch.utils.checkpoint.checkpoint(
                        create_custom_forward_vap(block, vap),
                        x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id,
                        use_reentrant=False
                    )
                else:
                    x, x_vap = vap(block, x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id)
            else:
                x = gradient_checkpoint_forward(
                    block,
                    use_recompute_for_this_block and use_gradient_checkpointing,
                    use_recompute_for_this_block and use_gradient_checkpointing_offload,
                    x, context, t_mod, freqs
                )


            # VACE
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
                    current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
                    current_vace_hint = torch.nn.functional.pad(current_vace_hint, (0, 0, 0, chunks[0].shape[1] - current_vace_hint.shape[1]), value=0)
                x = x + current_vace_hint * vace_scale

            # Animate
            if pose_latents is not None and face_pixel_values is not None:
                x = animate_adapter.after_transformer_block(block_id, x, motion_vec)
        if tea_cache is not None:
            tea_cache.store(x)

    x = dit.head(x, t)
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x
    # Remove reference latents
    if reference_latents is not None:
        x = x[:, reference_latents.shape[1]:]
        f -= 1
    x = dit.unpatchify(x, (f, h, w))
    return x


def image_embedder_fused_process(self, pipe, input_image, latents, height, width, tiled, tile_size, tile_stride):
    """Standard single-frame image embedding (extracted from WanVideoUnit_ImageEmbedderFused.process)."""
    if input_image is None or not pipe.dit.fuse_vae_embedding_in_latents:
        return {}
    pipe.load_models_to_device(self.onload_model_names)
    vae_dtype = next(pipe.vae.parameters()).dtype
    image = pipe.preprocess_image(input_image.resize((width, height)), torch_dtype=vae_dtype).transpose(0, 1)
    z = pipe.vae.encode([image], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
    latents[:, :, 0:1] = z
    return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z}


def apply_wan_video():
    diffsynth.pipelines.wan_video.WanVideoUnit_InputVideoEmbedder.process = input_video_embedder_process_patched
    diffsynth.pipelines.wan_video.WanVideoUnit_NoiseInitializer.process = noise_initializer_process_patched
    diffsynth.pipelines.wan_video.model_fn_wan_video = model_fn_wan_video_patched
    
apply_wan_video()