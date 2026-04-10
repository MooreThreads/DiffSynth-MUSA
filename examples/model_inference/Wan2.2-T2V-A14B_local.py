import os
os.environ['DIFFSYNTH_MODEL_BASE_PATH'] = '/path/to/models'

# Apply MUSA patches from DiffSynth-Studio-musa-patch
import sys
musa_patch_path = '<WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/musa_patches'
sys.path.insert(0, musa_patch_path)

# Import torch first
import torch

# Import and apply MUSA patches
import safetensors_patch
import wan_video
safetensors_patch.patch_safetensors()
safetensors_patch.patch_disk_map()

# Patch parse_device_type and device availability checks before importing diffsynth
import diffsynth.core.device.npu_compatible_device as npu_device

# Set up MUSA availability
IS_MUSA_AVAILABLE = hasattr(torch, "musa") and torch.musa.is_available()

# Patch parse_device_type before importing diffsynth
original_parse_device_type = npu_device.parse_device_type

def parse_device_type_musa(device):
    """Patched parse_device_type that supports musa."""
    import torch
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

npu_device.parse_device_type = parse_device_type_musa

# Patch get_device_type to return musa for MUSA
original_get_device_type = npu_device.get_device_type

def get_device_type_musa():
    """Get device type with MUSA support."""
    if IS_MUSA_AVAILABLE:
        return "musa"
    return original_get_device_type()

npu_device.get_device_type = get_device_type_musa

# Patch get_device_name for MUSA
def get_device_name_musa() -> str:
    """Get current device name based on device type."""
    device_type = get_device_type_musa()
    if device_type == "musa":
        return f"musa:{torch.musa.current_device()}"
    else:
        return f"{device_type}:{npu_device.get_device_id()}"

npu_device.get_device_name = get_device_name_musa

# Also patch the import in base_pipeline module
import diffsynth.diffusion.base_pipeline
diffsynth.diffusion.base_pipeline.parse_device_type = parse_device_type_musa

# Patch the device module
import diffsynth.core.device
diffsynth.core.device.parse_device_type = parse_device_type_musa
diffsynth.core.device.get_device_type = get_device_type_musa
diffsynth.core.device.get_device_name = get_device_name_musa

# Patch the VRAM layers module (which imports parse_device_type before our patch)
import diffsynth.core.vram.layers
diffsynth.core.vram.layers.parse_device_type = parse_device_type_musa

# Disable torch.compile to avoid triton compatibility issues
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.disable = True

from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig

# Get available VRAM
try:
    total_vram = torch.musa.mem_get_info("musa")[1] / (1024 ** 3)
except:
    total_vram = 32  # Default to 32GB if unable to detect

# VRAM config for large model with disk offload
vram_config = {
    "offload_dtype": "disk",  # Offload to disk
    "offload_device": "disk",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "musa",  # Use musa for MUSA
    "computation_dtype": torch.bfloat16,
    "computation_device": "musa",  # Use musa for MUSA
}

print(f"Using {total_vram:.1f}GB VRAM with disk offloading")

model_base_path = "/path/to/models/Wan2.2-T2V-A14B"

pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="musa:1",  # MUSA device
    model_configs=[
        ModelConfig(model_id=model_base_path, origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors", skip_download=True, **vram_config),
        ModelConfig(model_id=model_base_path, origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors", skip_download=True, **vram_config),
        ModelConfig(model_id=model_base_path, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", skip_download=True, **vram_config),
        ModelConfig(model_id=model_base_path, origin_file_pattern="Wan2.1_VAE.pth", skip_download=True, **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id=model_base_path, origin_file_pattern="google/umt5-xxl/", skip_download=True),
    redirect_common_files=False,
    vram_limit=total_vram - 2,  # Leave 2GB for overhead
)

# Text-to-video
# Text-to-video (720x1280 resolution)
video = pipe(
    prompt="Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    seed=0, tiled=True,
    # height=720, width=1280,
)
save_video(video, "video_Wan2.2-T2V-A14B_720x1280.mp4", fps=15, quality=5)
print("Video generation complete!")
