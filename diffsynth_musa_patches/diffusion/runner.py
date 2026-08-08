import torch
import random
import numpy as np
from dataclasses import dataclass
from PIL import Image
from .. import IS_MUSA, synchronize_if_needed
from ..fsdp import shard_text_encoder_fsdp2, shard_image_encoder_fsdp2
from ..fsdp.accelerator_no_sync import patch_accelerator_no_sync
from ..model_flops import BF16_PEAK_TFLOPS_PER_DEVICE, wan_dit_flops
import os
import time
from tqdm import tqdm
import diffsynth
import contextlib
from ..profiling import maybe_enable_profiling

_MFU_PEAK_TFLOPS_PER_DEVICE = BF16_PEAK_TFLOPS_PER_DEVICE


def calculate_mfu(
    flops_per_device,
    dit_fwd_bwd_time_s,
    peak_tflops_per_device=BF16_PEAK_TFLOPS_PER_DEVICE,
):
    """Calculate per-device MFU using synchronized DiT forward/backward time."""

    if flops_per_device < 0:
        raise ValueError("flops_per_device must be non-negative.")
    if dit_fwd_bwd_time_s <= 0:
        raise ValueError("dit_fwd_bwd_time_s must be positive.")
    if peak_tflops_per_device <= 0:
        raise ValueError("peak_tflops_per_device must be positive.")
    return flops_per_device / (dit_fwd_bwd_time_s * peak_tflops_per_device * 1e12)


@dataclass(frozen=True)
class MFUStepMetrics:
    flops_per_device: int
    dit_fwd_bwd_time_s: float
    micro_steps: int
    peak_tflops_per_device: float

    @property
    def flops_per_device_tflops(self):
        return self.flops_per_device / 1e12

    @property
    def mfu(self):
        return calculate_mfu(
            self.flops_per_device,
            self.dit_fwd_bwd_time_s,
            self.peak_tflops_per_device,
        )

    @property
    def mfu_percent(self):
        return self.mfu * 100


class MFUAccumulator:
    """Accumulate micro-step DiT work and emit optimizer-step MFU metrics."""

    def __init__(self, peak_tflops_per_device=BF16_PEAK_TFLOPS_PER_DEVICE):
        if peak_tflops_per_device <= 0:
            raise ValueError("peak_tflops_per_device must be positive.")
        self.peak_tflops_per_device = float(peak_tflops_per_device)
        self.reset()

    def add(self, flops_per_device, dit_fwd_bwd_time_s):
        if flops_per_device < 0:
            raise ValueError("flops_per_device must be non-negative.")
        if dit_fwd_bwd_time_s <= 0:
            raise ValueError("dit_fwd_bwd_time_s must be positive.")
        self.flops_per_device += int(flops_per_device)
        self.dit_fwd_bwd_time_s += float(dit_fwd_bwd_time_s)
        self.micro_steps += 1

    def snapshot(self):
        if self.micro_steps == 0:
            raise RuntimeError("Cannot calculate MFU before adding a micro-step.")
        return MFUStepMetrics(
            flops_per_device=self.flops_per_device,
            dit_fwd_bwd_time_s=self.dit_fwd_bwd_time_s,
            micro_steps=self.micro_steps,
            peak_tflops_per_device=self.peak_tflops_per_device,
        )

    def reset(self):
        self.flops_per_device = 0
        self.dit_fwd_bwd_time_s = 0.0
        self.micro_steps = 0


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
    print(f"args.batch_size = {getattr(args, 'batch_size', 'NOT FOUND') if args else 'args is None'}")

    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    # Apply no_sync patch conditionally based on --reshard_grad_accumulation
    if args is not None and getattr(args, 'reshard_grad_accumulation', False):
        print("[Patch] Applying Accelerator.no_sync patch (set_requires_all_reduce)")
        patch_accelerator_no_sync()

    # Use FusedAdamW on MUSA / fused AdamW on CUDA for better performance
    if IS_MUSA:
        import torch_musa.optim
        # optimizer = torch_musa.optim.FusedAdamW(
        optimizer = torch.optim.AdamW(
            model.trainable_modules(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            model.trainable_modules(),
            lr=learning_rate,
            weight_decay=weight_decay,
            fused=True,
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
        def _seed_worker(worker_id):
            worker_seed = seed + worker_id
            np.random.seed(worker_seed)
            random.seed(worker_seed)
            torch.manual_seed(worker_seed)
        worker_init_fn = _seed_worker

    batch_size = getattr(args, 'batch_size', 1) if args is not None else 1

    # MFU uses the logical DiT work performed by each device. FSDP shards the
    # parameters, while each rank still runs the complete DiT on its local batch.
    dit_model = model.pipe.dit
    mfu_hidden_size = int(dit_model.dim)
    mfu_ffn_dim = int(dit_model.blocks[0].ffn_dim)
    mfu_num_layers = len(dit_model.blocks)
    mfu_accumulator = MFUAccumulator()
    if accelerator.is_main_process:
        print(
            "[MFUConfig] "
            f"hidden_size={mfu_hidden_size}, ffn_dim={mfu_ffn_dim}, "
            f"num_layers={mfu_num_layers}, factor=3, "
            f"peak_per_device={BF16_PEAK_TFLOPS_PER_DEVICE:.1f} TFLOPS, "
            "time_basis=dit_forward_backward_only",
            flush=True,
        )

    # Cache mode: load .pth directly to GPU, no multi-process workers needed
    if dataset.load_from_cache:
        dataset.cache_map_location = accelerator.device
        num_workers = 0  # GPU tensors can't be shared across DataLoader worker processes
        print(f"[CacheMode] Loading .pth directly to {accelerator.device}, num_workers=0")

    dl_kwargs = dict(shuffle=True, num_workers=num_workers, generator=g, worker_init_fn=worker_init_fn)
    if dataset.load_from_cache:
        # Cache data is a tuple, not a dict — must use simple collate
        dataloader = torch.utils.data.DataLoader(
            dataset, collate_fn=lambda x: x[0], **dl_kwargs
        )
        print(f"[CacheMode] Using simple collate for cached tuple data")
    elif batch_size > 1:
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, collate_fn=video_collate_fn, **dl_kwargs
        )
        print(f"[BatchPatch] Using batch_size={batch_size}")
    else:
        dataloader = torch.utils.data.DataLoader(
            dataset, collate_fn=lambda x: x[0], **dl_kwargs
        )

    device_mesh = getattr(args, 'device_mesh', None) if args is not None else None

    # Cache mode: latents/context are pre-computed, skip VAE/text_encoder/image_encoder
    if dataset.load_from_cache:
        print("[CacheMode] Skipping VAE/text_encoder/image_encoder (using pre-computed data)")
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
        if getattr(model.pipe, 'text_encoder', None) is not None:
            text_encoder = torch.compile(model.pipe.text_encoder.to(accelerator.device))
            del model.pipe.text_encoder

            # Apply FSDP2 sharding to text_encoder if device_mesh is provided
            if device_mesh is not None:
                print(f"[Info] Applying FSDP2 sharding to text_encoder...")
                text_encoder = shard_text_encoder_fsdp2(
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
            print(f"[Info] Separating image_encoder from pipe for I2V training...")
            image_encoder = torch.compile(model.pipe.image_encoder.to(accelerator.device))
            del model.pipe.image_encoder
            model.pipe.image_encoder = None

            if device_mesh is not None:
                print(f"[Info] Applying FSDP2 sharding to image_encoder...")
                image_encoder = shard_image_encoder_fsdp2(
                    image_encoder,
                    mesh=device_mesh,
                    param_dtype=torch.bfloat16
                )
        else:
            if not hasattr(model.pipe, 'image_encoder') or model.pipe.image_encoder is None:
                model.pipe.image_encoder = None



    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    # Sync pipe.device to actual device after FSDP2/DDP wrapping.
    # With --initialize_model_on_cpu, pipe.device is "cpu" but models are now on GPU.
    accelerator.unwrap_model(model).pipe.device = accelerator.device


    # FSDP2 explicit prefetch (only when device_mesh is provided AND DiT blocks are FSDP-wrapped)
    if device_mesh is not None and hasattr(model.pipe.dit.blocks[0], 'set_modules_to_forward_prefetch'):
        explicit_prefetch_layer_num = int(os.environ.get("FSDP_EXPLICIT_PREFETCH_LAYER_NUM", "0"))
        num_dit_blocks = len(model.pipe.dit.blocks)
        if explicit_prefetch_layer_num > 0:
            for idx, block in enumerate(model.pipe.dit.blocks):
                if idx >= num_dit_blocks - explicit_prefetch_layer_num:
                    break
                layers_to_prefetch = [model.pipe.dit.blocks[idx + j] for j in range(1, explicit_prefetch_layer_num + 1)]
                block.set_modules_to_forward_prefetch(layers_to_prefetch)
            for idx, block in enumerate(model.pipe.dit.blocks):
                if idx < explicit_prefetch_layer_num:
                    continue
                layers_to_prefetch = [model.pipe.dit.blocks[idx - j] for j in range(1, explicit_prefetch_layer_num + 1)]
                block.set_modules_to_backward_prefetch(layers_to_prefetch)


    if vae is not None:
        vae.to(accelerator.device)

    if IS_MUSA:
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()
    else:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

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
        loss_log_file.write('step,loss,loss_avg,epoch,step_time_s,dit_fwd_bwd_time_s,transfer_time_s,units_time_s,loss_time_s,bwd_time_s,micro_steps,mfu_percent\n')
        loss_log_file.flush()
        print(f"[LossLog] Writing to {loss_log_path}")

    # Accelerator tracker (requires log_with="tensorboard" when creating Accelerator)
    # e.g. accelerator = Accelerator(log_with="tensorboard", project_dir=log_dir)
    try:
        accelerator.init_trackers("tboards", config=vars(args) if args is not None else {})
    except Exception:
        pass

    global_step = 0
    step_start_time = time.time()
    # --- End loss logging setup ---

    accum_steps = accelerator.gradient_accumulation_steps
    total_accums = (len(dataloader) // accum_steps) * num_epochs
    if max_train_steps is not None:
        total_accums = min(total_accums, max_train_steps)
    pbar = tqdm(total=total_accums, desc="Training")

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
                    _t_after_fwd = time.time()
                    synchronize_if_needed()
                    dit_bwd_start_time = time.perf_counter()
                    accelerator.backward(loss)
                    synchronize_if_needed()
                    dit_bwd_time = time.perf_counter() - dit_bwd_start_time
                    _t_after_bwd = time.time()
                    _uw = accelerator.unwrap_model(model)
                    dit_fwd_time = getattr(_uw, '_dit_fwd_time', None)
                    if dit_fwd_time is None:
                        raise RuntimeError(
                            "MFU timing metadata is missing; expected DiT forward time "
                            "from WanTrainingModule.step_dit_forward"
                        )
                    dit_fwd_bwd_time = dit_fwd_time + dit_bwd_time

                    micro_batch_size = int(getattr(_uw, '_mfu_batch_size', batch_size))
                    sequence_length = int(getattr(_uw, '_mfu_sequence_length', 0))
                    context_length = int(getattr(_uw, '_mfu_context_length', 0))
                    if sequence_length <= 0 or context_length <= 0:
                        raise RuntimeError(
                            "MFU shape metadata is missing; expected positive DiT sequence "
                            "and context lengths from WanTrainingModule.step_dit_forward"
                        )
                    mfu_accumulator.add(
                        wan_dit_flops(
                            micro_batch_size,
                            sequence_length,
                            context_length,
                            hidden_size=mfu_hidden_size,
                            ffn_dim=mfu_ffn_dim,
                            num_layers=mfu_num_layers,
                        ),
                        dit_fwd_bwd_time,
                    )

                    if max_grad_norm is not None:
                        accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                    scheduler.step()
                    optimizer.zero_grad()

                    # --- Log loss ---
                    if accelerator.sync_gradients:
                        # Gather loss from all ranks and compute average
                        loss_tensor = torch.tensor([loss.item()], device=accelerator.device)
                        gathered_losses = accelerator.gather(loss_tensor)
                        loss_val = gathered_losses.mean().item()
                        loss_window.append(loss_val)
                        loss_avg = sum(loss_window) / len(loss_window)
                        lr = optimizer.param_groups[0]['lr']
                        # Write to CSV file every step (main process only)
                        step_time = time.time() - step_start_time
                        step_start_time = time.time()
                        mfu_metrics = mfu_accumulator.snapshot()
                        mfu = mfu_metrics.mfu
                        pbar.set_postfix(
                            loss=f"{loss_val:.4f}",
                            epoch=epoch_id,
                            mfu=f"{mfu * 100:.2f}%",
                            refresh=False,
                        )
                        _transfer = getattr(_uw, '_transfer_time', 0.0)
                        _units = getattr(_uw, '_units_time', 0.0)
                        _loss_compute = getattr(_uw, '_loss_time', 0.0)
                        _bwd_time = _t_after_bwd - _t_after_fwd
                        if loss_log_file is not None:
                            loss_log_file.write(f'{global_step},{loss_val:.8f},{loss_avg:.8f},{epoch_id},{step_time:.3f},{mfu_metrics.dit_fwd_bwd_time_s:.3f},{_transfer:.3f},{_units:.3f},{_loss_compute:.3f},{_bwd_time:.3f},{mfu_metrics.micro_steps},{mfu_metrics.mfu_percent:.4f}\n')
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
                        mfu_accumulator.reset()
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
    text_encoder.to(device)
    if image_encoder is not None:
        image_encoder.to(device)

    if IS_MUSA:
        torch.musa.empty_cache()
    else:
        torch.cuda.empty_cache()

    # Override repeat=1: each sample only needs to be encoded once.
    dataset.repeat = 1

    # No FSDP2/DDP wrapping needed — pure inference.
    # Just shard data across GPUs with DistributedSampler.
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, shuffle=False, num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, sampler=sampler, collate_fn=lambda x: x[0], num_workers=num_workers,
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
