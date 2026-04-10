#!/usr/bin/env python
"""
Memory monitoring test for accelerate FSDP/ZeRO configurations.
This script monitors GPU memory during training to verify sharding is working.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import argparse
import threading
import time
import json

import accelerate
from accelerate import Accelerator


class MemoryMonitor:
    """Thread-safe memory monitor that records peak memory."""

    def __init__(self, device, interval=0.1):
        self.device = device
        self.interval = interval
        self.running = False
        self.thread = None
        self.peak_memory = 0.0
        self.memory_history = []
        self.lock = threading.Lock()

    def _monitor(self):
        while self.running:
            if hasattr(torch, 'musa') and torch.musa.is_available():
                current = torch.musa.memory_allocated() / (1024 ** 3)
                with self.lock:
                    self.memory_history.append(current)
                    if current > self.peak_memory:
                        self.peak_memory = current
            time.sleep(self.interval)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)

    def get_peak(self):
        with self.lock:
            return self.peak_memory

    def get_history(self):
        with self.lock:
            return list(self.memory_history)


class LargeMLP(nn.Module):
    """Large MLP model for memory testing."""

    def __init__(self, vocab_size=32000, hidden_size=4096, num_layers=8, intermediate_size=16384):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        layers = []
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(hidden_size, intermediate_size),
                nn.GELU(),
                nn.Linear(intermediate_size, hidden_size),
            ])
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        h = self.layers(h)
        return self.head(h)


class SimpleDataset(Dataset):
    def __init__(self, vocab_size=32000, seq_len=256, size=100):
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


def get_gpu_memory():
    """Get current GPU memory in GB."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        return {
            "allocated": torch.musa.memory_allocated() / (1024 ** 3),
            "reserved": torch.musa.memory_reserved() / (1024 ** 3),
            "max_allocated": torch.musa.max_memory_allocated() / (1024 ** 3),
        }
    return {"allocated": 0, "reserved": 0, "max_allocated": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_type", type=str, default="ddp")
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_steps", type=int, default=5)
    args = parser.parse_args()

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    # Clear memory
    if hasattr(torch, 'musa'):
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()

    accelerator.wait_for_everyone()

    # Results dict
    results = {
        "config_type": args.config_type,
        "rank": rank,
        "world_size": world_size,
        "model_config": {
            "vocab_size": args.vocab_size,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "intermediate_size": args.intermediate_size,
        },
        "memory": {}
    }

    # Initial memory
    mem_initial = get_gpu_memory()
    results["memory"]["initial"] = mem_initial

    if accelerator.is_main_process:
        print(f"\n{'=' * 70}")
        print(f"MEMORY TEST: {args.config_type}")
        print(f"{'=' * 70}")
        print(f"World size: {world_size} GPUs")
        print(f"Model: hidden={args.hidden_size}, layers={args.num_layers}")
        print(f"{'=' * 70}\n")

    # Create model
    model = LargeMLP(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        intermediate_size=args.intermediate_size,
    )

    total_params = sum(p.numel() for p in model.parameters())
    model_size_gb = total_params * 4 / 1e9  # fp32
    optimizer_size_gb = model_size_gb * 2  # AdamW: 2 states

    results["total_params"] = total_params
    results["model_size_gb"] = model_size_gb
    results["optimizer_size_gb"] = optimizer_size_gb

    if accelerator.is_main_process:
        print(f"Model parameters: {total_params:,}")
        print(f"Model size (fp32): {model_size_gb:.2f} GB")
        print(f"Optimizer states (AdamW): {optimizer_size_gb:.2f} GB")
        print(f"Total (model + optimizer): {model_size_gb + optimizer_size_gb:.2f} GB")
        print(f"")

    # Create data and optimizer
    dataset = SimpleDataset(vocab_size=args.vocab_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Prepare
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    # Memory after prepare
    accelerator.wait_for_everyone()
    mem_after_prepare = get_gpu_memory()
    results["memory"]["after_prepare"] = mem_after_prepare

    print(f"[Rank {rank}] Memory after prepare: {mem_after_prepare['allocated']:.2f} GB")

    # Start memory monitor
    monitor = MemoryMonitor(device=accelerator.device)
    monitor.start()

    # Training loop
    model.train()
    data_iter = iter(dataloader)

    print(f"[Rank {rank}] Starting training...")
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

        current_mem = get_gpu_memory()
        print(f"[Rank {rank}] Step {step + 1}/{args.num_steps}: Loss={loss.item():.4f}, "
              f"Alloc={current_mem['allocated']:.2f}GB, Peak={current_mem['max_allocated']:.2f}GB")

    # Stop monitor
    monitor.stop()
    accelerator.wait_for_everyone()

    # Final memory
    mem_final = get_gpu_memory()
    peak_from_monitor = monitor.get_peak()

    results["memory"]["final"] = mem_final
    results["memory"]["peak_from_monitor"] = peak_from_monitor

    # Calculate sharding efficiency
    expected_no_shard = model_size_gb + optimizer_size_gb  # Model + optimizer
    actual_peak = mem_final["max_allocated"]

    # Expected with sharding: (model params are gathered during compute, but optimizer is sharded)
    # For ZeRO-2/FSDP: optimizer states are sharded -> expected = model_size + optimizer_size/N
    # For ZeRO-3: everything sharded -> expected = (model_size + optimizer_size)/N during storage
    # But during forward/backward, params need to be gathered

    print(f"\n{'=' * 70}")
    print(f"[Rank {rank}] MEMORY SUMMARY: {args.config_type}")
    print(f"{'=' * 70}")
    print(f"Model size (fp32):         {model_size_gb:.2f} GB")
    print(f"Optimizer states:          {optimizer_size_gb:.2f} GB")
    print(f"Expected (no sharding):    {expected_no_shard:.2f} GB")
    print(f"Expected (opt sharding):   {model_size_gb + optimizer_size_gb/world_size:.2f} GB (ZeRO-2/FSDP)")
    print(f"Expected (full sharding):  {expected_no_shard/world_size:.2f} GB (ZeRO-3 storage)")
    print(f"{'=' * 70}")
    print(f"Initial memory:            {mem_initial['allocated']:.2f} GB")
    print(f"After prepare:             {mem_after_prepare['allocated']:.2f} GB")
    print(f"Peak during training:      {mem_final['max_allocated']:.2f} GB")
    print(f"Peak (monitor):            {peak_from_monitor:.2f} GB")
    print(f"{'=' * 70}")

    # Determine sharding status
    # With proper sharding, peak memory should be lower than no-shard
    # But during forward/backward, FSDP/ZeRO-3 still need to gather params
    # So we check the memory AFTER prepare (static memory for optimizer states)

    static_memory = mem_after_prepare['allocated']
    expected_static_shard = model_size_gb + optimizer_size_gb / world_size  # ZeRO-2/FSDP
    expected_static_no_shard = model_size_gb + optimizer_size_gb  # DDP

    print(f"Static memory analysis:")
    print(f"  Expected (no shard):      {expected_static_no_shard:.2f} GB")
    print(f"  Expected (opt shard):     {expected_static_shard:.2f} GB")
    print(f"  Actual:                   {static_memory:.2f} GB")

    if static_memory < expected_static_no_shard * 0.8:
        sharding_status = "✓ SHARDING ACTIVE"
    else:
        sharding_status = "~ NO SIGNIFICANT SHARDING"

    print(f"  Status: {sharding_status}")
    print(f"{'=' * 70}\n")

    results["sharding_status"] = sharding_status
    results["static_memory"] = static_memory
    results["expected_static_no_shard"] = expected_static_no_shard
    results["expected_static_shard"] = expected_static_shard

    # Save results to JSON
    if args.output_file:
        import os
        os.makedirs(os.path.dirname(args.output_file) if os.path.dirname(args.output_file) else ".", exist_ok=True)
        # Each rank writes to its own file
        rank_file = args.output_file.replace(".json", f"_rank{rank}.json")
        with open(rank_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[Rank {rank}] Results saved to {rank_file}")

    accelerator.end_training()
    return 0


if __name__ == "__main__":
    sys.exit(main())
