import torch
from PIL import Image
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

import diffsynth_musa_patches

from diffsynth.utils.data import save_video, VideoData
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig

# Auto-detect device type (MUSA or CUDA)
if diffsynth_musa_patches.IS_MUSA:
    target_device = "musa:0"
    try:
        total_vram = torch.musa.mem_get_info("musa")[1] / (1024 ** 3)
    except Exception:
        total_vram = 32
else:
    target_device = "cuda:0"
    try:
        total_vram = torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3)
    except Exception:
        total_vram = 32

# VRAM config for large model with disk offload
vram_config = {
    "offload_dtype": "disk",  # Offload to disk
    "offload_device": "disk",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": target_device,  # Use musa for MUSA
    "computation_dtype": torch.bfloat16,
    "computation_device": target_device,  # Use musa for MUSA
}

model_base_path = "/path/to/models/Wan2.2-I2V-A14B"
sft_model_path = None
lora_model_path = None

# Wan2.2 uses dual DiT (high_noise + low_noise)
if sft_model_path is None:
    dit_model_configs = [
        ModelConfig(model_id=model_base_path, origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors", skip_download=True, **vram_config),
        ModelConfig(model_id=model_base_path, origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors", skip_download=True, **vram_config),
    ]
else:
    dit_model_configs = [
        ModelConfig(path=sft_model_path + "/high_noise_model", **vram_config),
        ModelConfig(path=sft_model_path + "/low_noise_model", **vram_config),
    ]

pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device=target_device,
    model_configs=[
        *dit_model_configs,
        ModelConfig(model_id=model_base_path, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", skip_download=True, **vram_config),
        ModelConfig(model_id=model_base_path, origin_file_pattern="Wan2.1_VAE.pth", skip_download=True, **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id=model_base_path, origin_file_pattern="google/umt5-xxl/", skip_download=True),
    redirect_common_files=False,
    vram_limit=total_vram - 2,
)

if lora_model_path is not None:
    from diffsynth.core.loader.file import load_state_dict
    lora_state_dict = load_state_dict(lora_model_path, torch_dtype=torch.bfloat16, device="cpu")
    lora_state_dict = {k: v.to(target_device) for k, v in lora_state_dict.items()}
    pipe.load_lora(pipe.dit, state_dict=lora_state_dict, alpha=1)

image = Image.open("/path/to/datasets/examples_in_diffsynth/data/examples/wan/input_image.jpg").convert("RGB")

# Image-to-video
video = pipe(
    prompt="一艘小船正勇敢地乘风破浪前行。蔚蓝的大海波涛汹涌，白色的浪花拍打着船身，但小船毫不畏惧，坚定地驶向远方。阳光洒在水面上，闪烁着金色的光芒，为这壮丽的场景增添了一抹温暖。镜头拉近，可以看到船上的旗帜迎风飘扬，象征着不屈的精神与冒险的勇气。这段画面充满力量，激励人心，展现了面对挑战时的无畏与执着。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    input_image=image,
    seed=0, tiled=True,
    switch_DiT_boundary=0.9,
)

video_type = "original"
if sft_model_path:
    video_type = "full"
elif lora_model_path:
    video_type = "lora"

save_video(video, f"video_Wan2.2-I2V-A14B_{video_type}.mp4", fps=15, quality=5)
print("Video generation complete!")
