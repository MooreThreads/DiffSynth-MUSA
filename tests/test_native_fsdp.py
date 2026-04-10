#!/usr/bin/env python
"""
Test PyTorch native FSDP on MUSA without accelerate.
This script verifies if FSDP actually works on MUSA devices.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import argparse


def get_memory_gb():
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return torch.musa.memory_allocated() / (1024 ** 3)
    return 0


def get_max_memory_gb():
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return torch.musa.max_memory_allocated() / (1024 ** 3)
    return 0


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=16384)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_steps", type=int, default=3)
    args = parser.parse_args()

    # Get local rank and world size from env
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    # Initialize process group
    dist.init_process_group(backend="gloo")

    # Set device
    torch.musa.set_device(local_rank)
    torch.musa.empty_cache()
    torch.musa.reset_peak_memory_stats()

    print(f"[Rank {rank}] Starting test...")
    print(f"[Rank {rank}] World size: {world_size}")
    print(f"[Rank {rank}] Local rank: {local_rank}")

    # Create model
    model = LargeModel(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        intermediate_size=args.intermediate_size,
    )

    total_params = sum(p.numel() for p in model.parameters())
    model_size_gb = total_params * 4 / 1e9
    optimizer_size_gb = total_params * 8 / 1e9

    print(f"[Rank {rank}] Model params: {total_params:,}")
    print(f"[Rank {rank}] Model size (fp32): {model_size_gb:.2f} GB")
    print(f"[Rank {rank}] Optimizer size: {optimizer_size_gb:.2f} GB")

    mem_before = get_memory_gb()

    # Wrap with FSDP (without mixed_precision to avoid dtype issues)
    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=torch.musa.current_device(),
    )

    mem_after_fsdp = get_memory_gb()
    print(f"[Rank {rank}] Memory after FSDP: {mem_after_fsdp:.2f} GB")

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    mem_after_opt = get_memory_gb()

    # Calculate expected memory
    expected_no_shard = model_size_gb + optimizer_size_gb
    expected_opt_shard = model_size_gb + optimizer_size_gb / world_size
    expected_full_shard = (model_size_gb + optimizer_size_gb) / world_size

    print(f"\n[Rank {rank}] ===== FSDP SHARDING ANALYSIS =====")
    print(f"[Rank {rank}] Expected (no shard): {expected_no_shard:.2f} GB")
    print(f"[Rank {rank}] Expected (opt shard): {expected_opt_shard:.2f} GB")
    print(f"[Rank {rank}] Expected (full shard): {expected_full_shard:.2f} GB")
    print(f"[Rank {rank}] Actual (after FSDP+opt): {mem_after_opt:.2f} GB")

    if mem_after_opt < expected_opt_shard * 0.9:
        savings = (expected_opt_shard - mem_after_opt) / expected_opt_shard * 100
        print(f"[Rank {rank}] ✅ FSDP SHARDING CONFIRMED! Savings: {savings:.1f}%")
    elif mem_after_opt < expected_no_shard * 0.95:
        savings = (expected_no_shard - mem_after_opt) / expected_no_shard * 100
        print(f"[Rank {rank}] ⚠️ PARTIAL sharding. Savings: {savings:.1f}%")
    else:
        print(f"[Rank {rank}] ❌ No significant sharding")

    # Create sampler and dataloader
    dataset = DummyDataset(args.vocab_size, args.seq_len)
    sampler = DistributedSampler(dataset, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Training loop
    model.train()
    dist.barrier()

    for step in range(args.num_steps):
        batch = next(iter(dataloader))
        input_ids = batch["input_ids"].to(local_rank)
        labels = batch["labels"].to(local_rank)

        logits = model(input_ids)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        mem_step = get_memory_gb()
        mem_peak = get_max_memory_gb()
        print(f"[Rank {rank}] Step {step+1}: Loss={loss.item():.4f}, Mem={mem_step:.2f} GB, Peak={mem_peak:.2f} GB")

    dist.barrier()

    # Final memory summary
    final_mem = get_memory_gb()
    final_peak = get_max_memory_gb()

    print(f"\n{'='*70}")
    print(f"[Rank {rank}] FINAL MEMORY SUMMARY")
    print(f"{'='*70}")
    print(f"[Rank {rank}] Model size (fp32): {model_size_gb:.2f} GB")
    print(f"[Rank {rank}] Optimizer size: {optimizer_size_gb:.2f} GB")
    print(f"[Rank {rank}] Expected (opt shard): {expected_opt_shard:.2f} GB")
    print(f"[Rank {rank}] Actual: {mem_after_opt:.2f} GB")
    print(f"[Rank {rank}] Peak: {final_peak:.2f} GB")
    print(f"{'='*70}")

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
