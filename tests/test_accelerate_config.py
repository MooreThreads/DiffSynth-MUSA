#!/usr/bin/env python
"""
Test script for verifying accelerate FSDP/ZeRO configurations.
This script creates a simple MLP model and runs a few training steps.
Records GPU memory usage to verify sharding effectiveness.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import argparse

# Must be imported before any distributed initialization
import accelerate
from accelerate import Accelerator


def get_musa_memory_info():
    """Get MUSA GPU memory information."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        # Current device memory
        current_device = torch.musa.current_device()
        allocated = torch.musa.memory_allocated(current_device) / (1024 ** 3)  # GB
        reserved = torch.musa.memory_reserved(current_device) / (1024 ** 3)  # GB
        max_allocated = torch.musa.max_memory_allocated(current_device) / (1024 ** 3)  # GB
        return {
            "allocated": allocated,
            "reserved": reserved,
            "max_allocated": max_allocated,
        }
    return None


def print_memory_stats(prefix="", rank=0):
    """Print current memory statistics."""
    mem_info = get_musa_memory_info()
    if mem_info:
        print(f"[Rank {rank}] {prefix} Memory: Allocated={mem_info['allocated']:.3f}GB, "
              f"Reserved={mem_info['reserved']:.3f}GB, Max={mem_info['max_allocated']:.3f}GB")
        return mem_info
    return None


class SimpleMLP(nn.Module):
    """A simple MLP model for testing distributed training."""

    def __init__(self, vocab_size=1000, hidden_size=256, num_layers=4, intermediate_size=512):
        super().__init__()
        self.hidden_size = hidden_size

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, hidden_size)

        # MLP layers
        layers = []
        in_features = hidden_size
        for i in range(num_layers):
            layers.append(nn.Linear(in_features, intermediate_size))
            layers.append(nn.GELU())
            in_features = intermediate_size
            intermediate_size = max(hidden_size, intermediate_size // 2)

        self.mlp = nn.Sequential(*layers)

        # Output projection
        self.output_proj = nn.Linear(in_features, vocab_size)

    def forward(self, input_ids):
        # Embedding
        x = self.embedding(input_ids)

        # MLP layers
        x = self.mlp(x)

        # Output projection
        logits = self.output_proj(x)
        return logits


class DummyDataset(Dataset):
    """A simple dataset for testing."""

    def __init__(self, vocab_size=1000, seq_length=128, num_samples=100):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Random input and target sequences
        input_ids = torch.randint(0, self.vocab_size, (self.seq_length,))
        labels = torch.randint(0, self.vocab_size, (self.seq_length,))
        return {"input_ids": input_ids, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="Test accelerate configurations")
    parser.add_argument("--config_type", type=str, default="ddp", help="Configuration type being tested")
    parser.add_argument("--vocab_size", type=int, default=1000)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--seq_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    args = parser.parse_args()

    # Initialize accelerator
    accelerator = Accelerator()

    # Print distributed info
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if accelerator.is_main_process:
        print(f"=" * 70)
        print(f"Testing accelerate configuration: {args.config_type}")
        print(f"=" * 70)
        print(f"World size: {world_size}")
        print(f"Accelerate version: {accelerate.__version__}")
        print(f"PyTorch version: {torch.__version__}")
        # Check for MUSA (Moore Threads GPU)
        has_musa = hasattr(torch, 'musa') and torch.musa.is_available()
        has_cuda = torch.cuda.is_available()
        if has_musa:
            print(f"MUSA available: {has_musa}")
            print(f"MUSA devices: {torch.musa.device_count()}")
        elif has_cuda:
            print(f"CUDA available: {has_cuda}")
            print(f"CUDA devices: {torch.cuda.device_count()}")
        else:
            print(f"GPU: No CUDA/MUSA detected, running on CPU")
        print(f"=" * 70)

    accelerator.wait_for_everyone()

    # Record initial memory
    torch.musa.empty_cache() if hasattr(torch, 'musa') else None
    initial_mem = print_memory_stats("Initial", rank)

    # Create model
    model = SimpleMLP(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )

    # Create dataset and dataloader
    dataset = DummyDataset(
        vocab_size=args.vocab_size,
        seq_length=args.seq_length,
        num_samples=args.batch_size * 10,  # Enough for multiple batches
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Record memory before prepare
    before_prepare_mem = print_memory_stats("Before prepare", rank)

    # Prepare everything with accelerator
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    accelerator.wait_for_everyone()

    # Record memory after prepare (this is when sharding happens)
    after_prepare_mem = print_memory_stats("After prepare", rank)

    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")
        print(f"Starting training for {args.num_steps} steps...")

    # Training loop
    model.train()
    total_loss = 0.0

    data_iter = iter(dataloader)
    for step in range(args.num_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        # Forward pass
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        logits = model(input_ids)

        # Compute loss
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

        # Backward pass
        accelerator.backward(loss)

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

        # Record memory during training
        if step == 0:
            first_step_mem = print_memory_stats("First step", rank)
        elif step == args.num_steps - 1:
            last_step_mem = print_memory_stats("Last step", rank)

        if accelerator.is_main_process and (step + 1) % 2 == 0:
            print(f"Step {step + 1}/{args.num_steps}, Loss: {loss.item():.4f}")

    accelerator.wait_for_everyone()

    # Record final memory
    final_mem = print_memory_stats("Final", rank)

    avg_loss = total_loss / args.num_steps

    # Print memory summary on all ranks
    accelerator.wait_for_everyone()
    print(f"\n[Rank {rank}] ========== MEMORY SUMMARY for {args.config_type} ==========")
    if initial_mem:
        print(f"[Rank {rank}] Initial:     Allocated={initial_mem['allocated']:.3f}GB, Reserved={initial_mem['reserved']:.3f}GB")
    if after_prepare_mem:
        print(f"[Rank {rank}] After prep:   Allocated={after_prepare_mem['allocated']:.3f}GB, Reserved={after_prepare_mem['reserved']:.3f}GB")
    if final_mem:
        print(f"[Rank {rank}] Final:        Allocated={final_mem['allocated']:.3f}GB, Reserved={final_mem['reserved']:.3f}GB")
        print(f"[Rank {rank}] Max used:     Allocated={final_mem['max_allocated']:.3f}GB")
    print(f"[Rank {rank}] ============================================================\n")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print(f"=" * 70)
        print(f"Training completed successfully!")
        print(f"Average loss: {avg_loss:.4f}")
        print(f"Configuration {args.config_type} is working correctly!")
        print(f"=" * 70)

    accelerator.wait_for_everyone()
    accelerator.end_training()

    return 0


if __name__ == "__main__":
    sys.exit(main())
