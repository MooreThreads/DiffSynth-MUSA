import torch
import random
import numpy as np
from PIL import Image
from ..fsdp import shard_text_encoder_fsdp2, shard_image_encoder_fsdp2
import os
import time
from tqdm import tqdm
import diffsynth
import contextlib

# Conditional MUSA detection
try:
    import torch_musa
    _IS_MUSA = True
except ImportError:
    _IS_MUSA = False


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

    # Use FusedAdamW on MUSA / fused AdamW on CUDA for better performance
    if _IS_MUSA:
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
    dl_kwargs = dict(shuffle=True, num_workers=num_workers, generator=g, worker_init_fn=worker_init_fn)
    if batch_size > 1:
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, collate_fn=video_collate_fn, **dl_kwargs
        )
        print(f"[BatchPatch] Using batch_size={batch_size}")
    else:
        dataloader = torch.utils.data.DataLoader(
            dataset, collate_fn=lambda x: x[0], **dl_kwargs
        )
    
    vae = torch.compile(model.pipe.vae)
    model.pipe.vae_model_z_dim = model.pipe.vae.model.z_dim
    model.pipe.vae_upsampling_factor = model.pipe.vae.upsampling_factor

    del model.pipe.vae

    text_encoder = torch.compile(model.pipe.text_encoder.to(accelerator.device))
    del model.pipe.text_encoder

    # Apply FSDP2 sharding to text_encoder if device_mesh is provided
    # This shards the text_encoder across GPUs to save memory (~11GB -> ~1.4GB per GPU)
    device_mesh = getattr(args, 'device_mesh', None) if args is not None else None
    if device_mesh is not None:
        print(f"[Info] Applying FSDP2 sharding to text_encoder...")
        text_encoder = shard_text_encoder_fsdp2(
            text_encoder,
            mesh=device_mesh,
            param_dtype=torch.bfloat16
        )

    # Optionally handle image_encoder for I2V training
    # image_encoder is separated from pipe, FSDP2 sharded, and passed to model.forward()
    # If the model doesn't use image_encoder (T2V mode), this will be None
    image_encoder = None
    if hasattr(model.pipe, 'image_encoder') and model.pipe.image_encoder is not None:
        print(f"[Info] Separating image_encoder from pipe for I2V training...")
        image_encoder = torch.compile(model.pipe.image_encoder.to(accelerator.device))
        del model.pipe.image_encoder
        model.pipe.image_encoder = None  # Ensure pipe no longer references it

        if device_mesh is not None:
            print(f"[Info] Applying FSDP2 sharding to image_encoder...")
            image_encoder = shard_image_encoder_fsdp2(
                image_encoder,
                mesh=device_mesh,
                param_dtype=torch.bfloat16
            )
    else:
        # Ensure image_encoder attribute exists even in T2V mode
        if not hasattr(model.pipe, 'image_encoder') or model.pipe.image_encoder is None:
            model.pipe.image_encoder = None

    
    
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )
    
    
    # FSDP2 explicit prefetch (only when device_mesh is provided, i.e. FSDP2 mode)
    if device_mesh is not None:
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
    
    
    vae.to(accelerator.device)

    if _IS_MUSA:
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
        loss_log_file.write('step,loss,loss_avg,epoch,step_time_s\n')
        loss_log_file.flush()
        print(f"[LossLog] Writing to {loss_log_path}")

    # Accelerator tracker (requires log_with="tensorboard" when creating Accelerator)
    # e.g. accelerator = Accelerator(log_with="tensorboard", project_dir=log_dir)
    try:
        accelerator.init_trackers("diffsynth_training", config=vars(args) if args is not None else {})
    except Exception:
        pass

    global_step = 0
    step_start_time = time.time()
    # --- End loss logging setup ---

    accum_steps = accelerator.gradient_accumulation_steps
    total_accums = (len(dataloader) // accum_steps) * num_epochs
    pbar = tqdm(total=total_accums, desc="Training")

    for epoch_id in range(num_epochs):
        for data in dataloader:
            with accelerator.accumulate(model):
                optimizer.zero_grad() 
                if dataset.load_from_cache:
                    loss = model({}, inputs=data, vae=vae, text_encoder=text_encoder, image_encoder=image_encoder)
                else:
                    loss = model(data, vae=vae, text_encoder=text_encoder, image_encoder=image_encoder)
                accelerator.backward(loss)
                if max_grad_norm is not None:
                    accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                scheduler.step()
                pbar.set_postfix(loss=f"{loss.item():.4f}", epoch=epoch_id)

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
                    if loss_log_file is not None:
                        loss_log_file.write(f'{global_step},{loss_val:.8f},{loss_avg:.8f},{epoch_id},{step_time:.3f}\n')
                        loss_log_file.flush()
                    # Tensorboard / accelerator tracker every log_interval
                    if global_step % log_interval == 0:
                        accelerator.log({
                            'train/loss': loss_val,
                            'train/loss_avg': loss_avg,
                            'train/learning_rate': lr,
                            'train/epoch': epoch_id,
                        }, step=global_step)
                    global_step += 1
                # --- End log loss ---
            if accelerator.sync_gradients:
                pbar.update(1)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)
    pbar.close()
    # Cleanup logging
    if loss_log_file is not None:
        loss_log_file.close()
    try:
        accelerator.end_training()
    except Exception:
        pass
def apply_runner():
    diffsynth.diffusion.runner.launch_training_task = launch_training_task_patched

apply_runner()