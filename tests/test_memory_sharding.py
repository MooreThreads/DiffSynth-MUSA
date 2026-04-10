#!/usr/bin/env python
"""
Memory comparison test for accelerate FSDP/ZeRO configurations.
Uses a larger model to clearly demonstrate memory sharding effects.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import argparse
import json

# Must be imported before any distributed initialization
import accelerate
from accelerate import Accelerator


def get_gpu_memory_info():
    """Get GPU memory information in GB."""
    if hasattr(torch, 'musa') and torch.musa.is_available():
        current_device = torch.musa.current_device()
        return {
            "allocated": torch.musa.memory_allocated(current_device) / (1024 ** 3),
            "reserved": torch.musa.memory_reserved(current_device) / (1024 ** 3),
            "max_allocated": torch.musa.max_memory_allocated(current_device) / (1024 ** 3),
        }
    return {"allocated": 0, "reserved": 0, "max_allocated": 0}


def format_memory(mem_info):
    """Format memory info for display."""
    return f"Alloc: {mem_info['allocated']:.3f}GB, Res: {mem_info['reserved']:.3f}GB, Max: {mem_info['max_allocated']:.3f}GB"


class LargeMLP(nn.Module):
    """A larger MLP model to demonstrate memory sharding."""

    def __init__(self, vocab_size=32000, hidden_size=4096, num_layers=8, intermediate_size=8192):
        super().__init__()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, hidden_size)

        # MLP layers
        layers = []
        in_features = hidden_size
        for i in range(num_layers):
            layers.append(nn.Linear(in_features, intermediate_size))
            layers.append(nn.GELU())
            in_features = intermediate_size

        self.mlp = nn.Sequential(*layers)

        # Output projection
        self.output_proj = nn.Linear(in_features, vocab_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.mlp(x)
        logits = self.output_proj(x)
        return logits


class DummyDataset(Dataset):
    def __init__(self, vocab_size=32000, seq_length=256, num_samples=100):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        input_ids = torch.randint(0, self.vocab_size, (self.seq_length,))
        labels = torch.randint(0, self.vocab_size, (self.seq_length,))
        return {"input_ids": input_ids, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="Memory comparison test")
    parser.add_argument("--config_type", type=str, default="ddp")
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=8192)
    parser.add_argument("--seq_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_steps", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--output_json", type=str, default=None, help="Path to save results as JSON")
    args = parser.parse_args()

    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    results = {
        "config_type": args.config_type,
        "rank": rank,
        "world_size": world_size,
        "model_params": 0,
        "memory": {}
    }

    # Print header
    if accelerator.is_main_process:
        print(f"\n{'=' * 80}")
        print(f"MEMORY COMPARISON TEST: {args.config_type.upper()}")
        print(f"{'=' * 80}")
        print(f"World size: {world_size} GPUs")
        print(f"Model config: hidden={args.hidden_size}, layers={args.num_layers}, intermediate={args.intermediate_size}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"{'=' * 80}\n")

    accelerator.wait_for_everyone()

    # Clear cache and record initial memory
    if hasattr(torch, 'musa'):
        torch.musa.empty_cache()
    initial_mem = get_gpu_memory_info()
    results["memory"]["initial"] = initial_mem

    # Create model
    model = LargeMLP(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        intermediate_size=args.intermediate_size,
    )

    total_params = sum(p.numel() for p in model.parameters())
    results["model_params"] = total_params

    if accelerator.is_main_process:
        print(f"Total model parameters: {total_params:,} ({total_params * 4 / 1e9:.2f} GB in fp32)")

    dataset = DummyDataset(
        vocab_size=args.vocab_size,
        seq_length=args.seq_length,
        num_samples=args.batch_size * 10,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Memory before prepare
    before_prepare_mem = get_gpu_memory_info()
    results["memory"]["before_prepare"] = before_prepare_mem

    # Prepare with accelerator (this is where sharding happens)
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    accelerator.wait_for_everyone()

    # Memory after prepare - this shows sharding effect
    after_prepare_mem = get_gpu_memory_info()
    results["memory"]["after_prepare"] = after_prepare_mem

    # Calculate memory delta
    model_mem_delta = after_prepare_mem["allocated"] - before_prepare_mem["allocated"]

    print(f"[Rank {rank}] Memory after prepare: {format_memory(after_prepare_mem)}")
    print(f"[Rank {rank}] Memory delta (model + optimizer): {model_mem_delta:.3f}GB")

    # Training loop
    model.train()
    max_training_mem = after_prepare_mem["max_allocated"]

    data_iter = iter(dataloader)
    for step in range(args.num_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        input_ids = batch["input_ids"]
        labels = batch["labels"]

        logits = model(input_ids)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()

        current_mem = get_gpu_memory_info()
        max_training_mem = max(max_training_mem, current_mem["max_allocated"])

        if accelerator.is_main_process:
            print(f"[Rank {rank}] Step {step + 1}/{args.num_steps}, Loss: {loss.item():.4f}, "
                  f"Peak Mem: {max_training_mem:.3f}GB")

    accelerator.wait_for_everyone()

    # Final memory stats
    final_mem = get_gpu_memory_info()
    results["memory"]["final"] = final_mem
    results["memory"]["peak"] = max_training_mem

    # Print summary for this rank
    print(f"\n{'=' * 80}")
    print(f"[Rank {rank}] MEMORY SUMMARY: {args.config_type.upper()}")
    print(f"{'=' * 80}")
    print(f"Model parameters:     {total_params:,} ({total_params * 4 / 1e9:.2f} GB in fp32)")
    print(f"Initial memory:       {format_memory(initial_mem)}")
    print(f"After prepare:        {format_memory(after_prepare_mem)}")
    print(f"Peak during training: {max_training_mem:.3f}GB")
    print(f"Final memory:         {format_memory(final_mem)}")
    print(f"{'=' * 80}\n")

    accelerator.wait_for_everyone()

    # Save results to JSON if requested
    if args.output_json and accelerator.is_main_process:
        # Gather results from all ranks
        all_results = [None] * world_size
        all_results[rank] = results
        for r in range(world_size):
            if r != rank:
                all_results[r] = accelerator.gather(results)[r]

        with open(args.output_json, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"Results saved to {args.output_json}")

    accelerator.end_training()
    return 0


if __name__ == "__main__":
    sys.exit(main())
