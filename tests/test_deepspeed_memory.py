#!/usr/bin/env python
"""
DeepSpeed/FSDP memory comparison test using native memory reporting.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import argparse
import gc

import accelerate
from accelerate import Accelerator


class LargeModel(nn.Module):
    """A larger model to demonstrate memory sharding."""

    def __init__(self, vocab_size=32000, hidden_size=4096, num_layers=8, intermediate_size=16384):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, intermediate_size),
                nn.GELU(),
                nn.Linear(intermediate_size, hidden_size),
                nn.LayerNorm(hidden_size),
            ) for _ in range(num_layers)
        ])
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = h + layer(h)  # Residual connection
        return self.head(h)


class SimpleDataset(Dataset):
    def __init__(self, vocab_size=32000, seq_len=256, size=100):
        self.data = torch.randint(0, vocab_size, (size, seq_len))
        self.labels = torch.randint(0, vocab_size, (size, seq_len))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {"input_ids": self.data[idx], "labels": self.labels[idx]}


def get_memory_info(device):
    """Get memory info for MUSA or CUDA."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return {
            "allocated": torch.musa.memory_allocated(device) / 1e9,
            "reserved": torch.musa.memory_reserved(device) / 1e9,
            "max_allocated": torch.musa.max_memory_allocated(device) / 1e9,
        }
    elif torch.cuda.is_available():
        return {
            "allocated": torch.cuda.memory_allocated(device) / 1e9,
            "reserved": torch.cuda.memory_reserved(device) / 1e9,
            "max_allocated": torch.cuda.max_memory_allocated(device) / 1e9,
        }
    return {"allocated": 0, "reserved": 0, "max_allocated": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_type", type=str, default="ddp")
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=16384)
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--num_steps", type=int, default=3)
    args = parser.parse_args()

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    device = accelerator.device

    # Clear memory
    gc.collect()
    if hasattr(torch, 'musa'):
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print("\n" + "=" * 80)
        print(f"MEMORY TEST: {args.config_type}")
        print("=" * 80)
        print(f"World size: {world_size}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Hidden size: {args.hidden_size}")
        print(f"Num layers: {args.num_layers}")
        print(f"Intermediate size: {args.intermediate_size}")
        print("=" * 80 + "\n")

    # Record initial memory
    mem_initial = get_memory_info(device)

    # Create model
    model = LargeModel(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        intermediate_size=args.intermediate_size,
    )

    total_params = sum(p.numel() for p in model.parameters())
    model_size_gb = total_params * 4 / 1e9  # fp32

    if accelerator.is_main_process:
        print(f"Total parameters: {total_params:,}")
        print(f"Model size (fp32): {model_size_gb:.2f} GB")
        print(f"Expected optimizer (AdamW, 2 states): {model_size_gb * 2:.2f} GB")
        print(f"Expected total per GPU (no sharding): {model_size_gb * 3:.2f} GB")
        print(f"Expected total per GPU (full sharding x{world_size}): {model_size_gb * 3 / world_size:.2f} GB")
        print("")

    # Create data
    dataset = SimpleDataset(vocab_size=args.vocab_size, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Prepare
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    # Memory after prepare
    accelerator.wait_for_everyone()
    mem_after_prepare = get_memory_info(device)

    # Training loop
    model.train()
    data_iter = iter(dataloader)

    for step in range(args.num_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        logits = model(batch["input_ids"])
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch["labels"].view(-1))
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

        mem_step = get_memory_info(device)

        if accelerator.is_main_process or step == 0:
            print(f"[Rank {rank}] Step {step + 1}: Loss={loss.item():.4f}, "
                  f"Alloc={mem_step['allocated']:.2f}GB, Peak={mem_step['max_allocated']:.2f}GB")

    accelerator.wait_for_everyone()

    mem_final = get_memory_info(device)

    # Print summary
    print(f"\n{'=' * 80}")
    print(f"[Rank {rank}] MEMORY SUMMARY: {args.config_type}")
    print(f"{'=' * 80}")
    print(f"Initial:           Alloc={mem_initial['allocated']:.3f}GB, Peak={mem_initial['max_allocated']:.3f}GB")
    print(f"After prepare:     Alloc={mem_after_prepare['allocated']:.3f}GB, Peak={mem_after_prepare['max_allocated']:.3f}GB")
    print(f"Final:             Alloc={mem_final['allocated']:.3f}GB, Peak={mem_final['max_allocated']:.3f}GB")
    print(f"Model size:        {model_size_gb:.2f} GB (fp32)")
    print(f"Expected (shard):  {model_size_gb * 3 / world_size:.2f} GB per GPU with full sharding")
    print(f"Expected (no shard): {model_size_gb * 3:.2f} GB per GPU without sharding")

    # Calculate effective sharding
    actual_peak = mem_final['max_allocated']
    expected_sharded = model_size_gb * 3 / world_size
    expected_no_shard = model_size_gb * 3

    if actual_peak < expected_no_shard * 0.7:
        sharding_status = "✓ SHARDING ACTIVE"
    else:
        sharding_status = "~ PARTIAL/NO SHARDING"

    print(f"Sharding status:   {sharding_status}")
    print(f"{'=' * 80}\n")

    accelerator.end_training()
    return 0


if __name__ == "__main__":
    sys.exit(main())
