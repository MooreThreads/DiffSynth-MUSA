"""
Patch for safetensors to support MUSA devices.
safetensors.safe_open does not support MUSA devices directly,
so we patch it to load to CPU first and then move to MUSA.
"""

from safetensors import safe_open as original_safe_open


class MUSACompatibleSafeOpen:
    """Wrapper that loads to CPU first, then supports tensor access on MUSA device."""

    def __init__(self, path, framework="pt", device="cpu"):
        self.path = path
        self.framework = framework
        self.target_device = device
        self._file = None

        # Always load to CPU first since safetensors doesn't support MUSA
        self._file = original_safe_open(path, framework=framework, device="cpu")

    def keys(self):
        return self._file.keys()

    def get_tensor(self, name):
        tensor = self._file.get_tensor(name)
        # Move to target device if needed
        if self.target_device and str(self.target_device) != "cpu":
            tensor = tensor.to(self.target_device)
        return tensor

    def get_slice(self, name):
        return self._file.get_slice(name)


def safe_open_musa(path, framework="pt", device="cpu"):
    """Patched safe_open that handles MUSA devices."""
    if device and str(device).startswith("musa"):
        return MUSACompatibleSafeOpen(path, framework, device)
    return original_safe_open(path, framework, device)


def patch_safetensors():
    """Apply the safetensors patch."""
    import safetensors
    safetensors.safe_open = safe_open_musa

    # Also patch the module-level import
    import sys
    if 'safetensors' in sys.modules:
        sys.modules['safetensors'].safe_open = safe_open_musa


def patch_disk_map():
    """Patch disk_map.py to use our safe_open."""
    try:
        import diffsynth.core.vram.disk_map as disk_map
        disk_map.safe_open = safe_open_musa
    except ImportError:
        pass


# Auto-apply disk_map patch when module is imported (consistent with wan_video.py style)
patch_disk_map()
