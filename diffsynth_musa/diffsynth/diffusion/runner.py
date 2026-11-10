import torch
from torch.distributed.fsdp import FSDPModule
import random
import numpy as np
import functools
from PIL import Image
from diffsynth_musa import IS_MUSA
from diffsynth_musa.fsdp.accelerator_no_sync import patch_accelerator_no_sync
from diffsynth_musa.utils.model_flops import (
    BF16_PEAK_TFLOPS_PER_DEVICE,
    wan_dit_flops,
)
import os
import time
from tqdm import tqdm
import diffsynth
from diffsynth_musa.utils.profiling import maybe_enable_profiling


def _compile_text_encoder(text_encoder, device, *, assert_indirect_indexing=True):
    if not assert_indirect_indexing:
        # Explicit alternative: compile the complete encoder while disabling
        # its automatic index bounds checks, including token embeddings.
        return torch.compile(
            text_encoder, options={"assert_indirect_indexing": False}
        )
    if device.type == "musa":
        from diffsynth.models.wan_video_text_encoder import T5RelativeEmbedding

        for module in text_encoder.modules():
            if isinstance(module, T5RelativeEmbedding):
                # Compiling T5RelativeEmbedding generates device_assert for
                # its embedding indices. On MUSA these assertions cause large
                # device waits even with valid indices and a warmed graph.
                # Keep this module eager to avoid the generated assertions,
                # while retaining normal bounds checks and compiling the rest
                # of the frozen text encoder.
                module.forward = torch.compiler.disable(module.forward)
    return torch.compile(text_encoder)


def _seed_dataloader_worker(worker_id, base_seed):
    worker_seed = int(base_seed) + int(worker_id)
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32))
    torch.manual_seed(worker_seed)


def _reset_device_memory_stats():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _first_item_collate(batch):
    return batch[0]


def _build_training_dataloader(
    dataset,
    *,
    batch_size,
    num_workers,
    generator=None,
    worker_init_fn=None,
):
    """Build the training loader with one consistent set of options."""
    load_from_cache = dataset.load_from_cache
    if load_from_cache:
        num_workers = 0

    loader_kwargs = {
        "shuffle": True,
        "num_workers": num_workers,
        "generator": generator,
        "worker_init_fn": worker_init_fn,
        "in_order": True,
    }
    if not load_from_cache:
        loader_kwargs["pin_memory"] = True

    if load_from_cache or batch_size == 1:
        collate_fn = _first_item_collate
    else:
        collate_fn = video_collate_fn
        loader_kwargs["batch_size"] = batch_size
    loader_kwargs["collate_fn"] = collate_fn
    return torch.utils.data.DataLoader(dataset, **loader_kwargs)


def video_collate_fn(batch):
    """Custom collate function for video data."""
    if len(batch) == 1:
        return batch[0]

    collated = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]

        if values[0] is None:
            collated[key] = None
        elif isinstance(values[0], torch.Tensor):
            collated[key] = torch.stack(values, dim=0)
        elif isinstance(values[0], list):
            if len(values[0]) > 0 and isinstance(values[0][0], Image.Image):
                collated[key] = values  # List of PIL Images
            elif len(values[0]) > 0 and isinstance(values[0][0], torch.Tensor):
                stacked = [torch.stack(v, dim=0) for v in values]
                collated[key] = torch.stack(stacked, dim=0)
            else:
                collated[key] = values
        elif isinstance(values[0], (int, float, str, Image.Image)):
            collated[key] = values
        else:
            collated[key] = values

    return collated

def _prepare_vae_for_compile(vae, device):
    """Prepare VAE convolution layouts and compile inner encode with AOT eager."""
    if os.environ.get("DIFFSYNTH_VAE_CHANNELS_LAST", "0") == "1":
        # Wan VAE mixes spatial Conv2d and causal Conv3d layers. Convert only
        # convolution weights, using the memory format for each tensor rank.
        torch.nn.utils.convert_conv2d_weight_memory_format(vae, torch.channels_last)
        torch.nn.utils.convert_conv3d_weight_memory_format(vae, torch.channels_last_3d)
        conv2d = [module for module in vae.modules() if isinstance(module, torch.nn.Conv2d)]
        conv3d = [module for module in vae.modules() if isinstance(module, torch.nn.Conv3d)]
        assert all(module.weight.is_contiguous(memory_format=torch.channels_last) for module in conv2d)
        assert all(module.weight.is_contiguous(memory_format=torch.channels_last_3d) for module in conv3d)
        print(
            f"[VAE] Channels-last convolution weights: Conv2d={len(conv2d)}, "
            f"Conv3d={len(conv3d)}",
            flush=True,
        )
    vae_dtype = next(vae.parameters()).dtype
    vae.scale = [
        value.to(device=device, dtype=vae_dtype)
        if torch.is_tensor(value) else value
        for value in vae.scale
    ]
    if IS_MUSA:
        # MUSA-only: compile the inner VAE encode with aot_eager (no Inductor/Triton).
        vae.model.encode = torch.compile(
            vae.model.encode,
            backend="aot_eager",
            fullgraph=False,
            dynamic=False,
        )


def _normalize_checkpoint_trainable_names(model):
    """Keep hybrid-checkpoint parameter names aligned with state-dict keys."""
    original = model.trainable_param_names

    def trainable_param_names():
        return {
            name.replace("_checkpoint_wrapped_module.", "")
            for name in original()
        }

    model.trainable_param_names = trainable_param_names


def launch_training_task_patched(
    accelerator,
    dataset,
    model,
    model_logger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 8,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    # Apply no_sync patch conditionally based on --reshard_grad_accumulation
    if args is not None and getattr(args, 'reshard_grad_accumulation', False):
        patch_accelerator_no_sync()

    optimizer = torch.optim.AdamW(
        model.trainable_modules(),
        lr=learning_rate,
        weight_decay=weight_decay,
        fused=True,
    )

    # Hybrid checkpointing owns the per-block recompute path, so apply it
    # before accelerator.prepare() and disable the existing checkpoint wrapper.
    if args is not None and getattr(args, 'enable_hybrid_checkpoint', False):
        if not IS_MUSA:
            raise RuntimeError("--enable_hybrid_checkpoint currently requires MUSA")
        from torch_musa.distributed import (
            HybridCheckpointConfig,
            apply_hybrid_checkpoint,
        )

        dit_blocks = model.pipe.dit.blocks
        recompute_num_layers = getattr(args, 'recompute_num_layers', None)
        if recompute_num_layers is None:
            num_hybrid_layers = len(dit_blocks)
        else:
            num_hybrid_layers = min(max(recompute_num_layers, 0), len(dit_blocks))

        if num_hybrid_layers > 0:
            apply_hybrid_checkpoint(
                dit_blocks,
                HybridCheckpointConfig(num_layers=num_hybrid_layers),
            )
            _normalize_checkpoint_trainable_names(model)
        model.use_gradient_checkpointing = False
        model.use_gradient_checkpointing_offload = False
        print(
            f"[HybridCheckpoint] Wrapped DiT blocks [0, {num_hybrid_layers}) "
            f"({num_hybrid_layers} of {len(dit_blocks)} blocks); "
            "disabled the existing gradient checkpoint path"
        )

    # Scheduler with optional linear warmup
    warmup_steps = getattr(args, 'warmup_steps', 0) if args is not None else 0
    max_train_steps = getattr(args, 'max_train_steps', None) if args is not None else None
    if warmup_steps > 0:
        def _lr_lambda(current_step):
            return min(1.0, float(current_step) / float(max(1, warmup_steps)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        print(f"[Scheduler] Linear warmup for {warmup_steps} steps, then constant lr")
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    # Gradient clipping
    max_grad_norm = getattr(args, 'max_grad_norm', None) if args is not None else None

    # Seed for reproducible DataLoader
    seed = getattr(args, 'seed', None) if args is not None else None
    g = None
    worker_init_fn = None
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(seed)
        worker_init_fn = functools.partial(
            _seed_dataloader_worker,
            base_seed=seed,
        )

    batch_size = getattr(args, 'batch_size', 1) if args is not None else 1

    # MFU uses the logical DiT work performed by each device. FSDP shards the
    # parameters, while each rank still runs the complete DiT on its local batch.
    dit_model = model.pipe.dit
    mfu_hidden_size = int(dit_model.dim)
    mfu_ffn_dim = int(dit_model.blocks[0].ffn_dim)
    mfu_num_layers = len(dit_model.blocks)
    # Accumulate the logical work on this rank over all micro-steps in one
    # optimizer step. Frozen VAE/text encoder passes count forward FLOPs only.
    step_total_flops = 0
    micro_steps = 0

    # Cache mode: load .pth directly to GPU, no multi-process workers needed
    if dataset.load_from_cache:
        dataset.cache_map_location = accelerator.device
    dataloader = _build_training_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        generator=g,
        worker_init_fn=worker_init_fn,
    )

    device_mesh = getattr(args, 'device_mesh', None) if args is not None else None

    # Cache mode: latents/context are pre-computed, skip VAE/text_encoder/image_encoder
    if dataset.load_from_cache:
        vae = None
        text_encoder = None
        image_encoder = None
        # Save VAE metadata needed by DiT forward before deleting
        model.pipe.vae_model_z_dim = model.pipe.vae.model.z_dim
        model.pipe.vae_upsampling_factor = model.pipe.vae.upsampling_factor
        del model.pipe.vae
        model.pipe.vae = None
        if hasattr(model.pipe, 'text_encoder') and model.pipe.text_encoder is not None:
            del model.pipe.text_encoder
            model.pipe.text_encoder = None
        if hasattr(model.pipe, 'image_encoder') and model.pipe.image_encoder is not None:
            del model.pipe.image_encoder
            model.pipe.image_encoder = None
    else:
        vae = model.pipe.vae
        model.pipe.vae_model_z_dim = vae.model.z_dim
        model.pipe.vae_upsampling_factor = vae.upsampling_factor

        del model.pipe.vae

        # Text encoder: may be None for models without text branch (e.g. RLinf TI2V-5B)
        if getattr(model.pipe, "text_encoder", None) is not None:
            text_execution = getattr(args, "text_encoder_execution", "compiled")
            text_encoder = _compile_text_encoder(
                model.pipe.text_encoder.to(accelerator.device), accelerator.device,
                assert_indirect_indexing=text_execution != "compiled_no_index_asserts",
            )
            if accelerator.is_main_process:
                print(f"[TextEncoder] execution={text_execution}", flush=True)
            del model.pipe.text_encoder

            # Apply FSDP2 sharding to text_encoder if device_mesh is provided
            if device_mesh is not None:
                from diffsynth_musa.fsdp.shard import shard_text_encoder
                text_encoder = shard_text_encoder(
                    text_encoder,
                    mesh=device_mesh,
                    param_dtype=torch.bfloat16
                )
        else:
            text_encoder = None
            model.pipe.text_encoder = None

        # Optionally handle image_encoder for I2V training
        image_encoder = None
        if hasattr(model.pipe, 'image_encoder') and model.pipe.image_encoder is not None:
            image_encoder = torch.compile(model.pipe.image_encoder.to(accelerator.device))
            del model.pipe.image_encoder
            model.pipe.image_encoder = None

            if device_mesh is not None:
                from diffsynth_musa.fsdp.shard import shard_image_encoder
                image_encoder = shard_image_encoder(
                    image_encoder,
                    mesh=device_mesh,
                    param_dtype=torch.bfloat16
                )
        else:
            model.pipe.image_encoder = None



    # MUSA can deadlock when ZeRO-3 gradient reductions overlap parameter
    # all-gathers on separate streams. Keep collectives on the compute stream.
    deepspeed_plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if IS_MUSA and deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3:
        zero_config = deepspeed_plugin.deepspeed_config["zero_optimization"]
        zero_config["overlap_comm"] = False
        zero_config["stage3_prefetch_bucket_size"] = 0

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    # Keep root parameters unsharded from forward through backward.
    root_model = accelerator.unwrap_model(model)
    if isinstance(root_model, FSDPModule):
        root_model.set_reshard_after_forward(False, recurse=False)

    # Sync pipe.device to actual device after FSDP2/DDP wrapping.
    # With --initialize_model_on_cpu, pipe.device is "cpu" but models are now on GPU.
    root_model.pipe.device = accelerator.device
    # FSDP's master-weight upcast calls BasePipeline.to() and changes this
    # metadata too. Keep preprocessing, noise, timesteps and targets in FP32
    # for every backend; model_fn casts DiT inputs to the BF16 compute dtype.
    root_model.pipe.torch_dtype = torch.float32

    # Hybrid checkpoint wrappers contain the actual FSDP2 modules. Prefetch APIs
    # must receive those inner FSDP modules, not the outer activation wrappers.
    fsdp_dit_blocks = [
        getattr(block, '_checkpoint_wrapped_module', block)
        for block in model.pipe.dit.blocks
    ]
    keep_last_n_blocks_unsharded = int(os.environ.get("FSDP_KEEP_LAST_N_BLOCKS_UNSHARDED", "0"))
    if keep_last_n_blocks_unsharded < 0:
        raise ValueError("FSDP_KEEP_LAST_N_BLOCKS_UNSHARDED must be non-negative")
    if keep_last_n_blocks_unsharded > 0:
        for block in fsdp_dit_blocks[-keep_last_n_blocks_unsharded:]:
            if isinstance(block, FSDPModule):
                block.set_reshard_after_forward(False, recurse=False)

    if device_mesh is not None and hasattr(fsdp_dit_blocks[0], 'set_modules_to_forward_prefetch'):
        explicit_prefetch_layer_num = int(os.environ.get("FSDP_EXPLICIT_PREFETCH_LAYER_NUM", "0"))
        num_dit_blocks = len(fsdp_dit_blocks)
        if explicit_prefetch_layer_num > 0:
            for idx, block in enumerate(fsdp_dit_blocks):
                if idx >= num_dit_blocks - explicit_prefetch_layer_num:
                    break
                layers_to_prefetch = [fsdp_dit_blocks[idx + j] for j in range(1, explicit_prefetch_layer_num + 1)]
                block.set_modules_to_forward_prefetch(layers_to_prefetch)
            for idx, block in enumerate(fsdp_dit_blocks):
                if idx < explicit_prefetch_layer_num:
                    continue
                layers_to_prefetch = [fsdp_dit_blocks[idx - j] for j in range(1, explicit_prefetch_layer_num + 1)]
                block.set_modules_to_backward_prefetch(layers_to_prefetch)


    if vae is not None:
        vae.to(accelerator.device)
        _prepare_vae_for_compile(vae, accelerator.device)

    _reset_device_memory_stats()

    # --- Loss logging setup ---
    log_dir = getattr(args, 'log_dir', None) if args is not None else None
    log_interval = getattr(args, 'log_interval', 1) if args is not None else 10
    output_path = getattr(args, 'output_path', './models') if args is not None else './models'
    if log_dir is None:
        log_dir = os.path.join(output_path, 'logs')

    # Loss log file (CSV, main process only)
    loss_log_path = os.path.join(log_dir, 'loss.csv')
    loss_log_file = None
    from collections import deque
    loss_window = deque(maxlen=20)
    if accelerator.is_main_process:
        os.makedirs(log_dir, exist_ok=True)
        loss_log_file = open(loss_log_path, 'a')
        loss_log_file.write('step,loss,loss_avg,epoch,step_time_s,total_tflops_per_device,micro_steps,mfu_percent\n')
        loss_log_file.flush()
        print(f"[LossLog] Writing to {loss_log_path}")

    # Accelerator tracker (requires log_with="tensorboard" when creating Accelerator)
    # e.g. accelerator = Accelerator(log_with="tensorboard", project_dir=log_dir)
    try:
        accelerator.init_trackers("tboards", config=vars(args) if args is not None else {})
    except Exception:
        pass

    global_step = 0
    step_start_time = time.perf_counter()
    # --- End loss logging setup ---

    accum_steps = accelerator.gradient_accumulation_steps
    total_accums = (len(dataloader) // accum_steps) * num_epochs
    if max_train_steps is not None:
        total_accums = min(total_accums, max_train_steps)
    pbar = tqdm(
        total=total_accums,
        desc="Training",
        disable=not accelerator.is_main_process,
        # Keep tqdm's elapsed/remaining display and show the exact MFU step time
        # in the postfix instead of tqdm's smoothed s/it rate.
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
    )

    with maybe_enable_profiling(args, global_step) as profiler:
        for epoch_id in range(num_epochs):
            dataloader_iter = iter(dataloader)
            for _ in range(len(dataloader)):
                data = next(dataloader_iter)

                with accelerator.accumulate(model):
                    if dataset.load_from_cache:
                        loss = model({}, inputs=data, vae=vae, text_encoder=text_encoder, image_encoder=image_encoder)
                    else:
                        loss = model(data, vae=vae, text_encoder=text_encoder, image_encoder=image_encoder)
                    accelerator.backward(loss)
                    _uw = accelerator.unwrap_model(model)
                    micro_batch_size = int(getattr(_uw, '_mfu_batch_size', batch_size))
                    sequence_length = int(getattr(_uw, '_mfu_sequence_length', 0))
                    context_length = int(getattr(_uw, '_mfu_context_length', 0))
                    if sequence_length <= 0 or context_length <= 0:
                        raise RuntimeError(
                            "MFU shape metadata is missing; expected positive DiT sequence "
                            "and context lengths from WanTrainingModule.step_dit_forward"
                        )
                    step_total_flops += wan_dit_flops(
                        micro_batch_size,
                        sequence_length,
                        context_length,
                        hidden_size=mfu_hidden_size,
                        ffn_dim=mfu_ffn_dim,
                        num_layers=mfu_num_layers,
                    )
                    step_total_flops += int(getattr(_uw, '_mfu_vae_flops', 0)) if vae is not None else 0
                    step_total_flops += int(getattr(_uw, '_mfu_text_flops', 0)) if text_encoder is not None else 0
                    micro_steps += 1

                    if max_grad_norm is not None:
                        accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                    scheduler.step()
                    optimizer.zero_grad()

                    # --- Log loss ---
                    if accelerator.sync_gradients:
                        # Gather loss from all ranks and compute average
                        # Reuse the existing loss collective to gather every
                        # rank's actual FLOPs (variable video lengths differ).
                        local_flops = torch.tensor(
                            [step_total_flops], dtype=torch.float64,
                            device=accelerator.device,
                        )
                        local_metrics = torch.cat(
                            (loss.detach().reshape(1).to(torch.float64), local_flops)
                        )
                        gathered_metrics = accelerator.gather(local_metrics).reshape(-1, 2).cpu()
                        loss_val = gathered_metrics[:, 0].mean().item()
                        total_tflops = gathered_metrics[:, 1].mean().item() / 1e12
                        loss_window.append(loss_val)
                        loss_avg = sum(loss_window) / len(loss_window)
                        lr = optimizer.param_groups[0]['lr']
                        # Write to CSV file every step (main process only)
                        step_end_time = time.perf_counter()
                        step_time = step_end_time - step_start_time
                        step_start_time = step_end_time
                        mfu = total_tflops / (
                            step_time * BF16_PEAK_TFLOPS_PER_DEVICE
                        )
                        pbar.set_postfix(
                            {
                                "epoch": epoch_id,
                                "loss": f"{loss_val:.4f}",
                                "step_time_s": f"{step_time:.3f}",
                                "mfu": f"{mfu * 100:.2f}%",
                            },
                            refresh=False,
                        )
                        if loss_log_file is not None:
                            loss_log_file.write(f'{global_step},{loss_val:.8f},{loss_avg:.8f},{epoch_id},{step_time:.3f},{total_tflops:.6f},{micro_steps},{mfu * 100:.4f}\n')
                            loss_log_file.flush()
                        # Tensorboard / accelerator tracker every log_interval
                        if global_step % log_interval == 0:
                            accelerator.log({
                                'train/loss': loss_val,
                                'train/loss_avg': loss_avg,
                                'train/learning_rate': lr,
                                'train/epoch': epoch_id,
                                'train/mfu_percent': mfu * 100,
                            }, step=global_step)
                        global_step += 1
                        step_total_flops = 0
                        micro_steps = 0
                    # Advance once per complete training iteration, after forward,
                    # backward, optimizer, scheduler, zero_grad, and logging.
                    if profiler is not None:
                        profiler.step()
                    # --- End log loss ---
                if accelerator.sync_gradients:
                    pbar.update(1)
                    if max_train_steps is not None and global_step >= max_train_steps:
                        break
            reached_max_train_steps = max_train_steps is not None and global_step >= max_train_steps
            if save_steps is None and not reached_max_train_steps:
                model_logger.on_epoch_end(accelerator, model, epoch_id)
            if reached_max_train_steps:
                break
    reached_max_train_steps = max_train_steps is not None and global_step >= max_train_steps
    if reached_max_train_steps:
        if accelerator.is_main_process:
            print(f"[Training] Reached max_train_steps={max_train_steps}; skipping final checkpoint and exiting.")
    else:
        model_logger.on_training_end(accelerator, model, save_steps)
    pbar.close()
    # Cleanup logging
    if loss_log_file is not None:
        loss_log_file.close()
    try:
        accelerator.end_training()
    except Exception:
        pass
def launch_data_process_task_patched(
    accelerator,
    dataset,
    model,
    model_logger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers

    # Data process only needs VAE + text_encoder. Delete DiT immediately.
    vae = model.pipe.vae
    text_encoder = model.pipe.text_encoder
    image_encoder = getattr(model.pipe, 'image_encoder', None)

    if model.pipe.dit is not None:
        print("[DataProcess] Deleting DiT (not needed for data processing)")
        del model.pipe.dit
        model.pipe.dit = None

    device = accelerator.device
    vae.to(device)
    _prepare_vae_for_compile(vae, device)
    if text_encoder is not None:
        text_encoder.to(device)
    if image_encoder is not None:
        image_encoder.to(device)

    _reset_device_memory_stats()

    # Override repeat=1: each sample only needs to be encoded once.
    dataset.repeat = 1

    # No FSDP2/DDP wrapping needed — pure inference.
    # Just shard data across GPUs with DistributedSampler.
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, shuffle=False, num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, sampler=sampler, collate_fn=_first_item_collate, num_workers=num_workers,
    )

    for data_id, data in enumerate(tqdm(dataloader)):
        with torch.no_grad():
            folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
            os.makedirs(folder, exist_ok=True)
            save_path = os.path.join(
                model_logger.output_path,
                str(accelerator.process_index),
                f"{data_id}.pth",
            )
            data = model(data, vae=vae, text_encoder=text_encoder, image_encoder=image_encoder)
            torch.save(data, save_path)


def apply_runner():
    diffsynth.diffusion.runner.launch_training_task = launch_training_task_patched
    diffsynth.diffusion.runner.launch_data_process_task = launch_data_process_task_patched

apply_runner()
