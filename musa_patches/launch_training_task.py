import torch
from PIL import Image
from common_patches.shard_text_encoder_fsdp2 import shard_text_encoder_fsdp2
import time
import os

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
def patch_launch_training_task():
    """Patch launch_training_task to use torch_musa.optim.FusedAdamW instead of torch.optim.AdamW."""
    try:
        import torch_musa.optim
        from diffsynth.diffusion import runner
        from tqdm import tqdm

        original_launch_training_task = runner.launch_training_task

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
            print(f"[TrainingPatch] launch_training_task_patched called")
            print(f"[TrainingPatch] args.batch_size = {getattr(args, 'batch_size', 'NOT FOUND') if args else 'args is None'}")

            if args is not None:
                learning_rate = args.learning_rate
                weight_decay = args.weight_decay
                num_workers = args.dataset_num_workers
                save_steps = args.save_steps
                num_epochs = args.num_epochs

            # Use FusedAdamW from torch_musa
            optimizer = torch_musa.optim.FusedAdamW(
                model.trainable_modules(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
            
            batch_size = getattr(args, 'batch_size', 1) if args is not None else 1
            if batch_size > 1:
                dataloader = torch.utils.data.DataLoader(
                    dataset, batch_size=batch_size, shuffle=True,
                    collate_fn=video_collate_fn, num_workers=num_workers
                )
                print(f"[BatchPatch] Using batch_size={batch_size}")
            else:
                dataloader = torch.utils.data.DataLoader(
                    dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers
                )
            
            vae = torch.compile(model.pipe.vae)
            del model.pipe.vae
            
            text_encoder = torch.compile(model.pipe.text_encoder)
            del model.pipe.text_encoder
            
            # Apply FSDP2 sharding to text_encoder if device_mesh is provided
            # This shards the text_encoder across GPUs to save memory (~11GB -> ~1.4GB per GPU)
            if model.device_mesh is not None:
                print(f"[Info] Applying FSDP2 sharding to text_encoder...")
                text_encoder = shard_text_encoder_fsdp2(
                    text_encoder,
                    mesh=model.device_mesh,
                    param_dtype=torch.bfloat16
                )
        
            
            
            model, optimizer, dataloader, scheduler = accelerator.prepare(
                model, optimizer, dataloader, scheduler
            )
            
            
            # Explicit prefetch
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
            
            print(f"============================ loading models to gpus, max_memory_reserved: {torch.musa.max_memory_reserved() / 1024**2} MiB ==========================")
            torch.musa.empty_cache()
            torch.musa.reset_peak_memory_stats()
            print(f"============================ before training, max_memory_reserved: {torch.musa.max_memory_reserved() / 1024**2} MiB ==========================")
            
            for epoch_id in range(num_epochs):
                for data in tqdm(dataloader):
                    with accelerator.accumulate(model):
                        if dataset.load_from_cache:
                            loss = model({}, inputs=data, vae=vae, text_encoder=text_encoder)
                        else:
                            loss = model(data, vae=vae, text_encoder=text_encoder)
                        accelerator.backward(loss)
                        optimizer.step()
                        model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                        scheduler.step()
                if save_steps is None:
                    model_logger.on_epoch_end(accelerator, model, epoch_id)
            model_logger.on_training_end(accelerator, model, save_steps)

        runner.launch_training_task = launch_training_task_patched
        print("[TrainingPatch] Applied FusedAdamW optimizer patch")
    except ImportError:
        print("[TrainingPatch] torch_musa not available, skipping FusedAdamW patch")

patch_launch_training_task()