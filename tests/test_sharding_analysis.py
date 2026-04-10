#!/usr/bin/env python
"""
Detailed memory sharding analysis test.
Demonstrates the sharding effect by analyzing optimizer states.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import argparse

import accelerate
from accelerate import Accelerator


def get_memory_gb():
    """Get current GPU memory in GB."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return torch.musa.memory_allocated() / (1024 ** 3)
    return 0


def get_max_memory_gb():
    """Get max GPU memory in GB."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return torch.musa.max_memory_allocated() / (1024 ** 3)
    return 0


def reset_memory_stats():
    """Reset memory statistics."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()


class MLPModel(nn.Module):
    def __init__(self, hidden_size=2048, num_layers=4, vocab_size=10000):
        super().__init__()
        layers = [nn.Embedding(vocab_size, hidden_size)]
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(hidden_size, hidden_size * 4),
                nn.GELU(),
                nn.Linear(hidden_size * 4, hidden_size),
            ])
        layers.append(nn.Linear(hidden_size, vocab_size))
        self.model = nn.Sequential(*layers[: -1])
        self.head = layers[-1]

    def forward(self, x):
        return self.head(self.model(x))


class SimpleDataset(Dataset):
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


def analyze_optimizer_state(optimizer, model, rank):
    """Analyze optimizer state memory usage."""
    total_state_mem = 0
    total_param_mem = 0

    for param in model.parameters():
        param_mem = param.numel() * param.element_size()
        total_param_mem += param_mem

    for state in optimizer.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor):
                total_state_mem += v.numel() * v.element_size()

    return {
        "param_mem_gb": total_param_mem / (1024 ** 3),
        "state_mem_gb": total_state_mem / (1024 ** 3),
        "total_mem_gb": (total_param_mem + total_state_mem) / (1024 ** 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_type", type=str, default="ddp")
    parser.add_argument("--hidden_size", type=int, default=2048)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_steps", type=int, default=5)
    args = parser.parse_args()

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    reset_memory_stats()

    if accelerator.is_main_process:
        print("\n" + "=" * 80)
        print(f"SHARDING ANALYSIS: {args.config_type}")
        print("=" * 80)
        print(f"World size: {world_size}")
        print(f"Hidden size: {args.hidden_size}")
        print(f"Num layers: {args.num_layers}")
        print("=" * 80 + "\n")

    # Create model
    model = MLPModel(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        vocab_size=args.vocab_size
    )

    total_params = sum(p.numel() for p in model.parameters())
    param_size_fp32 = total_params * 4 / (1024 ** 3)  # 4 bytes per fp32

    # Expected optimizer state for AdamW: 2 states per param (momentum + variance)
    expected_optimizer_state = param_size_fp32 * 2

    if accelerator.is_main_process:
        print(f"Model parameters: {total_params:,}")
        print(f"Model size (fp32): {param_size_fp32:.3f} GB")
        print(f"Expected optimizer state (AdamW, 2 states): {expected_optimizer_state:.3f} GB")
        print(f"Total expected (model + optimizer): {param_size_fp32 + expected_optimizer_state:.3f} GB per GPU without sharding")
        print(f"Total expected with sharding ({world_size} GPUs): {(param_size_fp32 + expected_optimizer_state) / world_size:.3f} GB per GPU")

    # Prepare
    dataset = SimpleDataset(args.vocab_size, args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    mem_before_prepare = get_memory_gb()

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    # After prepare, we need to run one step to initialize optimizer states
    model.train()
    batch = next(iter(dataloader))
    logits = model(batch["input_ids"])
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch["labels"].view(-1))
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()

    mem_after_prepare = get_memory_gb()
    max_mem_after_prepare = get_max_memory_gb()

    accelerator.wait_for_everyone()

    # Analyze optimizer state
    opt_analysis = analyze_optimizer_state(optimizer, model, rank)

    print(f"\n[Rank {rank}] ========== SHARDING ANALYSIS ==========")
    print(f"[Rank {rank}] Config type: {args.config_type}")
    print(f"[Rank {rank}] Model parameters: {total_params:,} ({param_size_fp32:.3f} GB)")
    print(f"[Rank {rank}] Optimizer state on this rank: {opt_analysis['state_mem_gb']:.3f} GB")
    print(f"[Rank {rank}] Parameters on this rank: {opt_analysis['param_mem_gb']:.3f} GB")
    print(f"[Rank {rank}] Total on this rank: {opt_analysis['total_mem_gb']:.3f} GB")
    print(f"[Rank {rank}] GPU memory used: {mem_after_prepare:.3f} GB")
    print(f"[Rank {rank}] GPU memory peak: {max_mem_after_prepare:.3f} GB")

    # Calculate sharding efficiency
    expected_no_shard = param_size_fp32 + expected_optimizer_state
    actual_per_rank = opt_analysis['total_mem_gb']
    sharding_ratio = actual_per_rank / expected_no_shard * 100

    print(f"[Rank {rank}] Expected without sharding: {expected_no_shard:.3f} GB")
    print(f"[Rank {rank}] Actual per rank: {actual_per_rank:.3f} GB")
    print(f"[Rank {rank}] Sharding ratio: {sharding_ratio:.1f}%")

    if sharding_ratio < 60:
        print(f"[Rank {rank}] ✓ SIGNIFICANT SHARDING DETECTED")
    elif sharding_ratio < 80:
        print(f"[Rank {rank}] ~ PARTIAL SHARDING DETECTED")
    else:
        print(f"[Rank {rank}] ✗ NO SIGNIFICANT SHARDING (or model too small)")

    print(f"[Rank {rank}] ==========================================\n")

    # Continue training for a few more steps
    for step in range(args.num_steps - 1):
        batch = next(iter(dataloader))
        logits = model(batch["input_ids"])
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch["labels"].view(-1))
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

    accelerator.wait_for_everyone()

    final_max_mem = get_max_memory_gb()

    if accelerator.is_main_process:
        print("\n" + "=" * 80)
        print(f"FINAL SUMMARY: {args.config_type}")
        print("=" * 80)
        print(f"Peak GPU memory per rank: {final_max_mem:.3f} GB")
        print(f"Model + Optimizer on rank 0: {opt_analysis['total_mem_gb']:.3f} GB")
        print("=" * 80 + "\n")

    accelerator.end_training()
    return 0


if __name__ == "__main__":
    sys.exit(main())
