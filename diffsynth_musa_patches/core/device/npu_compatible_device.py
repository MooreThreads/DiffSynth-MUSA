import torch
import diffsynth
def parse_device_type_musa(device):
    """Patched parse_device_type that supports musa."""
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
    """Patch parse_device_type in all already-imported diffsynth submodules.

    Many modules import parse_device_type via 'from ..device import parse_device_type',
    which creates a local reference that is NOT updated by patching the original module.
    We walk all loaded diffsynth submodules and replace any such local reference.
    """
    import sys
    for name, mod in list(sys.modules.items()):
        if name.startswith("diffsynth") and hasattr(mod, "parse_device_type"):
            mod.parse_device_type = parse_device_type_musa


def apply_npu_compatible_device():
    diffsynth.core.device.npu_compatible_device.parse_device_type = parse_device_type_musa
    _patch_all_local_references()


apply_npu_compatible_device()