#!/usr/bin/env python3
"""Test what environment variables are set by accelerate launch."""

import os

print("=" * 60)
print("Environment Variables Check")
print("=" * 60)

fsdp_vars = [
    "ACCELERATE_USE_FSDP",
    "FSDP_VERSION",
    "FSDP_SHARDING_STRATEGY",
    "FSDP_OFFLOAD_PARAMS",
    "ACCELERATE_USE_DEEPSPEED",
]

for var in fsdp_vars:
    value = os.environ.get(var, "NOT SET")
    print(f"{var}: {value}")

print()
print(f"LOCAL_RANK: {os.environ.get('LOCAL_RANK', 'NOT SET')}")
print(f"WORLD_SIZE: {os.environ.get('WORLD_SIZE', 'NOT SET')}")
print(f"RANK: {os.environ.get('RANK', 'NOT SET')}")

# Now test what Accelerator sees
print()
print("=" * 60)
print("Accelerator State Check")
print("=" * 60)

from accelerate import Accelerator
accelerator = Accelerator()
print(f"Distributed type: {accelerator.distributed_type}")
print(f"Num processes: {accelerator.num_processes}")
print(f"Process index: {accelerator.process_index}")
print(f"Mixed precision: {accelerator.mixed_precision}")

# Check if FSDP plugin exists
if hasattr(accelerator, 'fsdp_plugin') and accelerator.fsdp_plugin is not None:
    print(f"FSDP plugin: {accelerator.fsdp_plugin}")
else:
    print("FSDP plugin: None")

# Check if DeepSpeed plugin exists
if hasattr(accelerator, 'deepspeed_plugin') and accelerator.deepspeed_plugin is not None:
    print(f"DeepSpeed plugin: {accelerator.deepspeed_plugin}")
else:
    print("DeepSpeed plugin: None")
