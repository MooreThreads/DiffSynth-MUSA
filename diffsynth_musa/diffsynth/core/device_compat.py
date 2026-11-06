"""MUSA compatibility for upstream device selection."""

import sys

import torch
import diffsynth
from diffsynth_musa import IS_MUSA


def parse_device_type_musa(device):
    """Parse the device type, including MUSA devices."""
    if isinstance(device, str):
        if device.startswith("cuda"):
            return "cuda"
        elif device.startswith("npu"):
            return "npu"
        elif device.startswith("musa"):
            return "musa"
        else:
            return "cpu"
    elif isinstance(device, torch.device):
        return device.type


def _patch_all_local_references():
    """Update modules that imported parse_device_type before this patch."""
    for name, mod in list(sys.modules.items()):
        if name.startswith("diffsynth") and hasattr(mod, "parse_device_type"):
            mod.parse_device_type = parse_device_type_musa


def apply_npu_compatible_device():
    if not IS_MUSA:
        return
    diffsynth.core.device.npu_compatible_device.parse_device_type = parse_device_type_musa
    _patch_all_local_references()


apply_npu_compatible_device()
