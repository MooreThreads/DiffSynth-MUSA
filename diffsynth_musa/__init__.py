import os
import warnings
import torch


def _is_musa_available():
    """Check if MUSA (Moore Threads) backend is available."""
    try:
        import torch_musa
        return torch.musa.is_available()
    except (ImportError, AttributeError):
        return False


IS_MUSA = _is_musa_available()


def synchronize_if_needed():
    """Synchronize the active accelerator for accurate device timings."""
    if IS_MUSA:
        torch.musa.synchronize()
    else:
        torch.cuda.synchronize()


if IS_MUSA:
    # torchada (PyPI) is a transparent adapter that, on import, redirects
    # torch.cuda.* -> torch.musa.* (device/tensor ops, memory, sync, Stream/Event,
    # nccl->mccl, is_cuda, etc.). It replaces the hand-written cuda->musa
    # monkey-patching that used to live in patch_after_import_torch().
    # FORCE_CUDA_AVAILABLE keeps torch.cuda.is_available() reporting the MUSA
    # device, matching the previous behaviour and upstream CUDA-availability checks.
    os.environ.setdefault("TORCHADA_FORCE_CUDA_AVAILABLE", "1")
    try:
        import torchada  # noqa: F401
    except ImportError:
        warnings.warn(
            "torchada is not installed; the cuda->musa shim is disabled. "
            "Install it with: uv pip install torchada --nodeps",
            stacklevel=2,
        )
    # torchada does not manage these two guards; keep them for MUSA.
    os.environ["NVTE_TORCH_COMPILE"] = "0"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"


def patch_before_import_diffsynth():
    from .diffsynth.models import wan_video_dit
    from .diffsynth.pipelines import wan_video
    from .diffsynth.core.data import unified_dataset, relation_art_image_compat
    from .diffsynth.core import device_compat
    from .diffsynth.diffusion import runner


# Apply patch
patch_before_import_diffsynth()
