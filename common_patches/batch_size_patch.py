"""
Patch for supporting batch_size > 1 in training.

This patch adds:
1. --batch_size argument to training parsers
2. Modified DataLoader with proper collate_fn for batch processing
3. Batched forward pass in training module

Usage:
    accelerate launch train.py --batch_size 8 ...

WARNING: Video training consumes huge VRAM. Single GPU batch_size=8 may require:
- Very low resolution (e.g., 256x448)
- Very few frames (e.g., 21-41)
- Large VRAM (80GB+)

For most cases, use gradient_accumulation_steps or multi-GPU instead.
"""

import torch
from PIL import Image


def add_batch_size_arg():
    """Add --batch_size argument to parsers."""
    from diffsynth.diffusion import parsers

    # Store original add_general_config
    original_add_general_config = parsers.add_general_config

    def patched_add_general_config(parser):
        parser = original_add_general_config(parser)
        # Add batch_size argument if not already added
        try:
            parser.add_argument("--batch_size", type=int, default=1,
                              help="Batch size per GPU. WARNING: Video training needs huge VRAM!")
        except:
            pass  # Already added
        return parser

    parsers.add_general_config = patched_add_general_config

    # Also patch add_video_size_config if it exists
    if hasattr(parsers, 'add_video_size_config'):
        original_add_video_size_config = parsers.add_video_size_config

        def patched_add_video_size_config(parser):
            parser = original_add_video_size_config(parser)
            try:
                parser.add_argument("--batch_size", type=int, default=1,
                                  help="Batch size per GPU. WARNING: Video training needs huge VRAM!")
            except:
                pass
            return parser

        parsers.add_video_size_config = patched_add_video_size_config


def video_collate_fn(batch):
    """
    Custom collate function for video data.

    Args:
        batch: List of samples, each sample is a dict

    Returns:
        Collated dict with batched data
    """
    if len(batch) == 1:
        # Single sample, return as-is (original behavior)
        return batch[0]

    collated = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]

        if values[0] is None:
            collated[key] = None
        elif isinstance(values[0], torch.Tensor):
            # Stack tensors along new batch dimension
            collated[key] = torch.stack(values, dim=0)
        elif isinstance(values[0], list):
            if len(values[0]) > 0 and isinstance(values[0][0], Image.Image):
                # List of PIL Images (video frames) - keep as list of lists
                collated[key] = values
            elif len(values[0]) > 0 and isinstance(values[0][0], torch.Tensor):
                # List of tensors - stack each and then stack batch
                stacked_per_sample = [torch.stack(v, dim=0) for v in values]
                collated[key] = torch.stack(stacked_per_sample, dim=0)
            else:
                # Other lists (strings, etc.)
                collated[key] = values
        elif isinstance(values[0], (int, float, str)):
            # Scalars - keep as list
            collated[key] = values
        elif isinstance(values[0], Image.Image):
            # Single PIL Image
            collated[key] = values
        else:
            # Unknown type - keep as list
            collated[key] = values

    return collated


def patch_runner():
    """Patch runner.py to support batch_size."""
    from diffsynth.diffusion import runner

    # Store original launch_training_task
    original_launch_training_task = runner.launch_training_task

    def patched_launch_training_task(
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
        if args is not None:
            learning_rate = args.learning_rate
            weight_decay = args.weight_decay
            num_workers = args.dataset_num_workers
            save_steps = args.save_steps
            num_epochs = args.num_epochs

        # Get batch_size from args
        batch_size = getattr(args, 'batch_size', 1) if args is not None else 1

        optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

        # Modified DataLoader with batch_size support
        if batch_size > 1:
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=video_collate_fn,
                num_workers=num_workers
            )
            print(f"[Batch Patch] Using batch_size={batch_size}")
        else:
            # Original behavior for batch_size=1
            dataloader = torch.utils.data.DataLoader(
                dataset,
                shuffle=True,
                collate_fn=lambda x: x[0],
                num_workers=num_workers
            )

        # Only move model to GPU if not using FSDP/FSDP2 with CPU initialization
        # FSDP2 handles device placement in accelerator.prepare()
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
                            print(f"[Batch Patch] Moved non-trainable model '{model_name}' to {accelerator.device}")
                # Update pipe.device so transfer_data_to_device uses the correct device
                if hasattr(pipe, 'device'):
                    pipe.device = accelerator.device
                    print(f"[Batch Patch] Updated pipe.device to {accelerator.device}")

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

        # Debug: Print pipe.device before training loop
        if hasattr(model, 'pipe'):
            print(f"[Batch Patch] BEFORE TRAINING: pipe.device={model.pipe.device}, accelerator.device={accelerator.device}")

        for epoch_id in range(num_epochs):
            for data in runner.tqdm(dataloader):
                with accelerator.accumulate(model):
                    optimizer.zero_grad()
                    # Move data to device (accelerate's prepare may not handle custom collate fully)
                    data = move_to_device(data, accelerator.device)
                    if dataset.load_from_cache:
                        loss = model({}, inputs=data)
                    else:
                        loss = model(data)

                    # Print loss at each step
                    if accelerator.is_main_process:
                        loss_value = loss.item() if isinstance(loss, torch.Tensor) else loss
                        global_step = model_logger.num_steps
                        print(f"[Step {global_step}] loss: {loss_value:.6f}")

                    accelerator.backward(loss)
                    optimizer.step()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                    scheduler.step()
            if save_steps is None:
                model_logger.on_epoch_end(accelerator, model, epoch_id)
        model_logger.on_training_end(accelerator, model, save_steps)

    runner.launch_training_task = patched_launch_training_task

    # Also patch launch_data_process_task for consistency
    original_launch_data_process_task = runner.launch_data_process_task

    def patched_launch_data_process_task(
        accelerator,
        dataset,
        model,
        model_logger,
        num_workers=8,
        args=None,
    ):
        if args is not None:
            num_workers = args.dataset_num_workers

        # Data process task always uses batch_size=1 for simplicity
        dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=False,
            collate_fn=lambda x: x[0],
            num_workers=num_workers
        )
        model.to(device=accelerator.device)
        model, dataloader = accelerator.prepare(model, dataloader)

        for data_id, data in enumerate(runner.tqdm(dataloader)):
            with accelerator.accumulate(model):
                with torch.no_grad():
                    import os
                    folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                    os.makedirs(folder, exist_ok=True)
                    save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                    data = model(data)
                    torch.save(data, save_path)

    runner.launch_data_process_task = patched_launch_data_process_task


def apply_batch_size_patch():
    """Apply all batch_size related patches."""
    try:
        add_batch_size_arg()
        patch_runner()
        print("[Batch Patch] Successfully applied batch_size patches")
    except Exception as e:
        print(f"[Batch Patch] Failed to apply patches: {e}")


# Auto-apply when module is imported
apply_batch_size_patch()
