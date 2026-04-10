#!/usr/bin/env python
"""
Detailed memory analysis test for accelerate FSDP/ZeRO on MUSA.
This script provides detailed memory breakdown to verify sharding is working.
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


def get_memory():
    """Get memory info in GB."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return {
            "allocated": torch.musa.memory_allocated() / (1024 ** 3),
            "reserved": torch.musa.memory_reserved() / (1024 ** 3),
            "max_allocated": torch.musa.max_memory_allocated() / (1024 ** 3),
        }
    return {"allocated": 0, "reserved": 0, "max_allocated": 0}


def reset_memory():
    """Reset memory stats."""
    gc.collect()
    if hasattr(torch, 'musa'):
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        return x + self.norm(self.fc2(F.gelu(self.fc1(x))))


class LargeModel(nn.Module):
    def __init__(self, vocab_size=32000, hidden_size=4096, num_layers=8, intermediate_size=16384):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_size, intermediate_size)
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


class DummyDataset(Dataset):
    def __init__(self, vocab_size, seq_len, size=50):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {
            "input_ids": torch.randint(0, self.vocab_size, (self.seq_len,)),
            "labels": torch.randint(0, self.vocab_size, (self.seq_len,))
        }


def analyze_model_memory(model):
    """Analyze model memory footprint."""
    param_count = sum(p.numel() for p in model.parameters())
    param_size_fp32 = param_count * 4 / 1e9  # 4 bytes per fp32
    param_size_bf16 = param_count * 2 / 1e9  # 2 bytes per bf16

    # AdamW has 2 states (momentum + variance) per parameter
    optimizer_size = param_count * 8 / 1e9  # 8 bytes per param (2 states * 4 bytes)

    return {
        "param_count": param_count,
        "param_size_fp32": param_size_fp32,
        "param_size_bf16": param_size_bf16,
        "optimizer_size": optimizer_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_type", type=str, default="ddp")
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--num_steps", type=int, default=3)
    args = parser.parse_args()

    # Check if accelerate is properly configured
    print(f"\n{'=' * 70}")
    print(f"DETAILED SHARDING ANALYSIS: {args.config_type}")
    print(f"{'=' * 70}")

    # Initialize accelerator
    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    print(f"[Rank {rank}] World size: {world_size}")
    print(f"[Rank {rank}] Accelerator distributed type: {accelerator.distributed_type}")
    print(f"[Rank {rank}] Mixed precision: {accelerator.mixed_precision}")

    # Check if using DeepSpeed
    try:
        import deepspeed
        if hasattr(accelerator, 'deepspeed_plugin') and accelerator.deepspeed_plugin is not None:
            print(f"[Rank {rank}] DeepSpeed enabled: Yes")
            print(f"[Rank {rank}] DeepSpeed config: {accelerator.deepspeed_plugin.deepspeed_config}")
    except ImportError:
        pass

    # Check if using FSDP
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    is_fsdp = accelerator.distributed_type == accelerate.DistributedType.FSDP
    print(f"[Rank {rank}] FSDP enabled: {is_fsdp}")

    accelerator.wait_for_everyone()
    reset_memory()

    # Create model
    model = LargeModel(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        intermediate_size=args.intermediate_size,
    )

    model_info = analyze_model_memory(model)
    print(f"\n[Rank {rank}] Model info:")
    print(f"  Parameters: {model_info['param_count']:,}")
    print(f"  Size (fp32): {model_info['param_size_fp32']:.2f} GB")
    print(f"  Size (bf16): {model_info['param_size_bf16']:.2f} GB")
    print(f"  Optimizer (AdamW): {model_info['optimizer_size']:.2f} GB")

    # Memory before prepare
    mem_before = get_memory()

    # Prepare
    dataset = DummyDataset(args.vocab_size, args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    accelerator.wait_for_everyone()

    # Memory after prepare (this is where sharding happens)
    mem_after_prepare = get_memory()

    # Calculate memory delta
    mem_delta = mem_after_prepare['allocated'] - mem_before['allocated']

    print(f"\n[Rank {rank}] Memory analysis:")
    print(f"  Before prepare: {mem_before['allocated']:.2f} GB")
    print(f"  After prepare:  {mem_after_prepare['allocated']:.2f} GB")
    print(f"  Delta (model + optimizer): {mem_delta:.2f} GB")

    # Expected memory without sharding
    if accelerator.mixed_precision == "bf16":
        expected_model = model_info['param_size_bf16']
    else:
        expected_model = model_info['param_size_fp32']

    expected_no_shard = expected_model + model_info['optimizer_size']

    # Expected with optimizer sharding (ZeRO-2 / FSDP)
    expected_opt_shard = expected_model + model_info['optimizer_size'] / world_size

    # Expected with full sharding (ZeRO-3 storage)
    expected_full_shard = (expected_model + model_info['optimizer_size']) / world_size

    print(f"\n[Rank {rank}] Expected memory analysis:")
    print(f"  No sharding:     {expected_no_shard:.2f} GB")
    print(f"  Opt sharding:    {expected_opt_shard:.2f} GB (ZeRO-2 / FSDP)")
    print(f"  Full sharding:   {expected_full_shard:.2f} GB (ZeRO-3 storage)")

    # Determine if sharding is active
    print(f"\n[Rank {rank}] Sharding status:")

    # Check based on actual vs expected
    if mem_delta < expected_full_shard * 1.5:
        status = "✓ FULL SHARDING ACTIVE"
        efficiency = (expected_no_shard - mem_delta) / expected_no_shard * 100
    elif mem_delta < expected_opt_shard * 1.5:
        status = "✓ OPTIMIZER SHARDING ACTIVE"
        efficiency = (expected_no_shard - mem_delta) / expected_no_shard * 100
    elif mem_delta < expected_no_shard * 0.9:
        status = "~ PARTIAL SHARDING"
        efficiency = (expected_no_shard - mem_delta) / expected_no_shard * 100
    else:
        status = "✗ NO SHARDING DETECTED"
        efficiency = 0

    print(f"  Status: {status}")
    print(f"  Memory savings: {efficiency:.1f}%")

    # Check if the wrapped model is FSDP
    if is_fsdp:
        print(f"  Model is FSDP-wrapped: {isinstance(model.module, FSDP) if hasattr(model, 'module') else 'Unknown'}")

    # Training to measure peak
    model.train()
    for step in range(args.num_steps):
        batch = next(iter(dataloader))
        logits = model(batch["input_ids"])
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch["labels"].view(-1))
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

        if step == 0:
            mem_step1 = get_memory()
            print(f"\n[Rank {rank}] Step 1 memory: {mem_step1['allocated']:.2f} GB (peak: {mem_step1['max_allocated']:.2f} GB)")

    accelerator.wait_for_everyone()
    mem_final = get_memory()

    print(f"\n[Rank {rank}] Final memory: {mem_final['allocated']:.2f} GB")
    print(f"[Rank {rank}] Peak memory: {mem_final['max_allocated']:.2f} GB")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"[Rank {rank}] SUMMARY: {args.config_type}")
    print(f"{'=' * 70}")
    print(f"Config type:       {args.config_type}")
    print(f"World size:        {world_size}")
    print(f"Distributed type:  {accelerator.distributed_type}")
    print(f"Mixed precision:   {accelerator.mixed_precision}")
    print(f"Static memory:     {mem_delta:.2f} GB")
    print(f"Peak memory:       {mem_final['max_allocated']:.2f} GB")
    print(f"Sharding status:   {status}")
    print(f"Memory savings:    {efficiency:.1f}%")
    print(f"{'=' * 70}\n")

    accelerator.end_training()


if __name__ == "__main__":
    sys.exit(main())
