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
    target_device = "musa:1"
    try:
        total_vram = torch.musa.mem_get_info(target_device)[1] / (1024 ** 3)
    except Exception:
        total_vram = 32
else:
    target_device = "cuda:1"
    try:
        total_vram = torch.cuda.mem_get_info(target_device)[1] / (1024 ** 3)
    except Exception:
        total_vram = 32

# VRAM config for large model with disk offload
vram_config = {
    "offload_dtype": "disk",  # Offload to disk
    "offload_device": "disk",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": target_device,
    "computation_dtype": torch.bfloat16,
    "computation_device": target_device,
}

model_base_path = "/path/to/models/Wan2.2-T2V-A14B"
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

print(f"Using {total_vram:.1f}GB VRAM with disk offloading")

pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device=target_device,  # MUSA device
    model_configs=[
        *dit_model_configs,
        ModelConfig(model_id=model_base_path, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", skip_download=True, **vram_config),
        ModelConfig(model_id=model_base_path, origin_file_pattern="Wan2.1_VAE.pth", skip_download=True, **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id=model_base_path, origin_file_pattern="google/umt5-xxl/", skip_download=True),
    redirect_common_files=False,
    vram_limit=total_vram - 2,  # Leave 2GB for overhead
)

if lora_model_path is not None:
    from diffsynth.core.loader.file import load_state_dict
    lora_state_dict = load_state_dict(lora_model_path, torch_dtype=torch.bfloat16, device="cpu")
    lora_state_dict = {k: v.to(target_device) for k, v in lora_state_dict.items()}
    pipe.load_lora(pipe.dit, state_dict=lora_state_dict, alpha=1)

# Text-to-video
video = pipe(
    prompt="一名宇航员身穿太空服，面朝镜头骑着一匹机械马在火星表面驰骋。红色的荒凉地表延伸至远方，点缀着巨大的陨石坑和奇特的岩石结构。机械马的步伐稳健，扬起微弱的尘埃，展现出未来科技与原始探索的完美结合。宇航员手持操控装置，目光坚定，仿佛正在开辟人类的新疆域。背景是深邃的宇宙和蔚蓝的地球，画面既科幻又充满希望，让人不禁畅想未来的星际生活。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    seed=0, tiled=True,
)

video_type = "original"
if sft_model_path:
    video_type = "full"
elif lora_model_path:
    video_type = "lora"

save_video(video, f"video_Wan2.2-T2V-14B_{video_type}.mp4", fps=15, quality=5)
print("Video generation complete!")
