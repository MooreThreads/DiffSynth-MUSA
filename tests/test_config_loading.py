#!/usr/bin/env python3
"""Test config loading."""

import os
from accelerate.commands.config import load_config_from_file
from accelerate.utils import DistributedType

configs = [
    "<WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/tools/configs/accelerate_config_fsdp.yaml",
    "<WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/tools/configs/accelerate_config_zero2.yaml",
    "<WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/tools/configs/accelerate_config_zero3.yaml",
    "<WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/tools/configs/accelerate_config_fsdp2.yaml",
]

for config_path in configs:
    print(f"\n{'=' * 60}")
    print(f"Testing: {config_path}")
    print('=' * 60)

    defaults = load_config_from_file(config_path)
    print(f"distributed_type: {defaults.distributed_type}")
    print(f"Type: {type(defaults.distributed_type)}")
    print(f"Is FSDP? {defaults.distributed_type == DistributedType.FSDP}")
    print(f"Is MULTI_MUSA? {defaults.distributed_type == DistributedType.MULTI_MUSA}")
