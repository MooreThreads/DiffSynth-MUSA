import os
import sys
import torch
import torch.utils
import torch.utils.data
from contextlib import nullcontext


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


def patch_before_import_diffsynth():
    from .models import wan_video_dit
    from .pipelines import wan_video
    from .core.data import unified_dataset, operators
    from .core.device import npu_compatible_device
    from .core.vram import disk_map, layers
    from .diffusion import runner, training_module



def patch_after_import_torch():
    """Apply MUSA-specific torch patches. Only runs when MUSA is available."""
    if not IS_MUSA:
        return

    import torch_musa

    # 1. Patch for torch.xxx
    torch.cuda.is_available = torch.musa.is_available
    torch.cuda.current_device = lambda : f'musa:{torch.musa.current_device()}'
    torch.cuda.device_count = torch.musa.device_count
    torch.cuda.set_device = torch.musa.set_device
    torch.cuda.DoubleTensor = torch.musa.DoubleTensor
    torch.cuda.FloatTensor = torch.musa.FloatTensor
    torch.cuda.LongTensor = torch.musa.LongTensor
    torch.cuda.HalfTensor = torch.musa.HalfTensor
    torch.cuda.BFloat16Tensor = torch.musa.BFloat16Tensor
    torch.cuda.IntTensor = torch.musa.IntTensor
    torch.cuda.synchronize = torch.musa.synchronize
    torch.cuda.get_rng_state = torch.musa.get_rng_state
    torch.cuda.set_rng_state = torch.musa.set_rng_state
    torch.cuda.random.get_rng_state = torch.musa.get_rng_state
    torch.cuda.synchronize = torch.musa.synchronize
    torch.cuda.empty_cache = torch.musa.empty_cache
    torch.Tensor.cuda = torch.Tensor.musa
    torch.cuda.manual_seed = torch.musa.manual_seed
    torch.cuda.Event = torch.musa.Event
    torch.cuda.Stream = torch.musa.Stream
    torch.cuda.stream = torch.musa.stream
    torch.cuda.get_device_properties = torch.musa.get_device_properties
    # add torch.musa.current_devce() to activate torch.musa.default_generators
    d = torch.musa.current_device()
    torch.cuda.default_generators = torch.musa.default_generators
    # torch.cuda.amp = torch.musa.amp
    # Memory
    torch.cuda.memory_allocated = torch.musa.memory_allocated
    torch.cuda.max_memory_allocated = torch.musa.max_memory_allocated
    torch.cuda.memory_reserved = torch.musa.memory_reserved
    torch.cuda.max_memory_reserved = torch.musa.max_memory_reserved
    torch.cuda.memory._record_memory_history = torch.musa.memory._record_memory_history
    torch.cuda.memory._snapshot = torch.musa.memory._snapshot

    # (yehua.zhang) replace lazy_call to avoid cpu memory leak,
    # because failure of cuda init in lazy_call will cause endless operation of emplace back.
    torch.cuda._lazy_call = torch.musa.core._lazy_init._lazy_call
    torch.cuda._lazy_init = torch.musa.core._lazy_init._lazy_init

    # 2.Patch for torch args related to cuda/musa
    def hook_cuda_device(device):
        if isinstance(device, str) and device.startswith("cuda"):
            return device.replace("cuda", "musa")
        if isinstance(device, torch.device) and device.type == "cuda":
            return torch.device("musa", device.index)
        return device

    def maybe_hook_cuda_args(args, kwargs):
        new_args = []
        for arg in args:
            new_args.append(hook_cuda_device(arg))
        if "device" in kwargs:
            v = kwargs["device"]
            kwargs['device'] = hook_cuda_device(v)
        return tuple(new_args), kwargs

    # retain torch.full reference
    original_full = torch.full
    # redeine torch.zeros
    def patched_full(*args, **kwargs):
        args, kwargs = maybe_hook_cuda_args(args, kwargs)
        result = original_full(*args, **kwargs)
        return result
    torch.full = patched_full

    # retain torch.tensor reference
    original_tensor = torch.tensor
    # redefine torch.tensor
    def patched_tensor(*args, **kwargs):
        if 'device' in kwargs and kwargs['device'] == 'cuda':
            kwargs['device'] = 'musa'
        result = original_tensor(*args, **kwargs)
        return result
    torch.tensor = patched_tensor

    # redefine torch.Tensor type
    orig_type = torch.Tensor.type
    def musa_type(*args, **kwargs):
        result = orig_type(*args, **kwargs)
        if isinstance(result, str):
            result = result.replace("musa", "cuda")
        return result
    torch.Tensor.type = musa_type

    # retain torch.zeros reference
    original_zeros = torch.zeros
    # redeine torch.zeros
    def patched_zeros(*args, **kwargs):
        if 'device' in kwargs and kwargs['device'] == 'cuda':
            kwargs['device'] = 'musa'
        result = original_zeros(*args, **kwargs)
        return result
    torch.zeros = patched_zeros

    # retain torch.empty reference
    original_empty = torch.empty
    # redifine torch.empty
    def patched_empty(*args, **kwargs):
        if 'device' in kwargs and kwargs['device'] == 'cuda':
            kwargs['device'] = 'musa'
        result = original_empty(*args, **kwargs)
        return result
    torch.empty = patched_empty

    # Original tensor class
    original_is_cuda = torch.Tensor.is_cuda
    def always_cuda(self):
        return self.is_musa

    # TODO : this patch may be override by transformer_engine patch
    # we'd better unify this patch with transformer_engine patch.
    torch.Tensor.is_cuda = property(always_cuda)

    # 3. Patch for nccl/mccl
    origin_init_process_group = torch.distributed.init_process_group
    def patched_init_process_group(*args, **kwargs):
        if 'backend' in kwargs and kwargs['backend'] == 'nccl':
            kwargs['backend'] = 'mccl'
        result = origin_init_process_group(*args, **kwargs)
        return result
    torch.distributed.init_process_group = patched_init_process_group

    # 3. disable pin memory
    # def pin_memory(data, device=None):
    #     return data
    # torch.utils.data._utils.pin_memory.pin_memory = pin_memory

    # 4. disable nvtx
    def _pass_pvtx(*args, **kwargs):
        return
    torch.cuda.nvtx.range_push = _pass_pvtx
    torch.cuda.nvtx.range_pop = _pass_pvtx

    # 5. disable dynamo
    os.environ["NVTE_TORCH_COMPILE"] = "0"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"

    def noop(func):
        return func
    torch.jit.script = noop

    def get_device_capability_musa():
        # TODO(@ai-dist-infra): check device capability for MUSA backend
        if torch.version.__version__ > "2.5.0":
            return (8, 3)
        return [8, 3]
    torch.cuda.get_device_capability = get_device_capability_musa

def py_patch():
    if sys.version_info >= (3.9, 0):
        return
    import math
    def lcm(a, b):
        return abs(a * b) // math.gcd(a, b)
    math.lcm = lcm
    return

# Apply patch
py_patch()

patch_before_import_diffsynth()

# patch_after_import_torch()
