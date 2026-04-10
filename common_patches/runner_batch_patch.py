"""
Runner Batch Patch - Add batch training support to launch_training_task.

This patch modifies the DataLoader to support batch_size > 1 and provides
a custom collate function for batching multiple samples together.
"""

import os
import torch
from tqdm import tqdm


def batch_collate_fn(batch):
    """Collate function for batching multiple samples.

    Args:
        batch: List of samples from the dataset, each sample is a dict

    Returns:
        Batched data dict where list-type values are grouped into lists of lists
    """
    if len(batch) == 1:
        # Single sample, return as-is (original behavior)
        return batch[0]

    # Multiple samples - batch them together
    batched_data = {}

    # Get all keys from the first sample
    keys = batch[0].keys()

    for key in keys:
        values = [sample[key] for sample in batch]

        # Check if all values are lists (like video frames)
        if all(isinstance(v, list) for v in values):
            # Keep as list of lists for batch processing
            batched_data[key] = values
        else:
            # For scalar values, keep as list
            batched_data[key] = values

    return batched_data


def launch_training_task_batched(
    accelerator,
    dataset,
    model,
    model_logger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    batch_size: int = 1,
    args=None,
):
    """Training task with batch support.

    Args:
        batch_size: Number of samples per batch. Default 1 (no batching).
    """
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        batch_size = getattr(args, 'batch_size', 1)

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    # Use batch_size and custom collate function
    if batch_size > 1:
        print(f"[Info] DataLoader using batch_size={batch_size} with custom collate function")
        dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=True,
            batch_size=batch_size,
            collate_fn=batch_collate_fn,
            num_workers=num_workers
        )
    else:
        # Original behavior for single sample
        dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=True,
            collate_fn=lambda x: x[0],
            num_workers=num_workers
        )

    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader, desc=f"Epoch {epoch_id+1}/{num_epochs}"):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                scheduler.step()
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)


def apply_runner_batch_patch():
    """Apply the batch training patch to the runner module."""
    try:
        from diffsynth.diffusion import runner

        # Store original function for fallback
        runner._original_launch_training_task = runner.launch_training_task

        # Replace with batched version
        runner.launch_training_task = launch_training_task_batched

        print("[Info] Applied runner batch patch - batch training enabled")
    except ImportError:
        pass


apply_runner_batch_patch()
