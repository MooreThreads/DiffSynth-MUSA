
from safetensors import safe_open as original_safe_open
import diffsynth

class SafeOpenCompat:
    """Wrapper that loads tensors to CPU first, then moves to the target device.

    This is needed for devices that safetensors does not natively support
    (e.g. MUSA, NPU). For CUDA and CPU, the original safe_open is used directly.
    """

    def __init__(self, path, framework="pt", device="cpu"):
        self.target_device = device
        self._file = original_safe_open(path, framework=framework, device="cpu")

    def keys(self):
        return self._file.keys()

    def get_tensor(self, name):
        tensor = self._file.get_tensor(name)
        if self.target_device and str(self.target_device) != "cpu":
            tensor = tensor.to(self.target_device)
        return tensor

    def get_slice(self, name):
        return self._file.get_slice(name)


def safe_open_compat(path, framework="pt", device="cpu"):
    """Patched safe_open that handles non-standard devices via CPU fallback."""
    if device and str(device) not in ("cpu", "") and not str(device).startswith("cuda"):
        return SafeOpenCompat(path, framework, device)
    return original_safe_open(path, framework, device)


def patch_safetensors():
    """Apply the safetensors patch."""
    import safetensors
    safetensors.safe_open = safe_open_compat

    import sys
    if 'safetensors' in sys.modules:
        sys.modules['safetensors'].safe_open = safe_open_compat


def apply_disk_map():
    diffsynth.core.vram.disk_map.safe_open = safe_open_compat

# Auto-apply disk_map patch when module is imported
apply_disk_map()
