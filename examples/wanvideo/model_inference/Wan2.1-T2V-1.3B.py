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

model_base_path = "/path/to/models/Wan2.1-T2V-1.3B"
sft_model_path = None
lora_model_path = None
dit_model_config = ModelConfig(model_id=model_base_path, origin_file_pattern="diffusion_pytorch_model*.safetensors", skip_download=True, **vram_config) \
    if sft_model_path is None else  ModelConfig(path=sft_model_path, **vram_config)

pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device=target_device,
    model_configs=[
        dit_model_config,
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
    # Move LoRA weights to computation device (MUDA/CUDA)
    lora_state_dict = {k: v.to(target_device) for k, v in lora_state_dict.items()}
    pipe.load_lora(pipe.dit, state_dict=lora_state_dict, alpha=1)

# Text-to-video
video = pipe(
    prompt="纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，两只耳朵立起，神情专注而欢快。阳光洒在它身上，使得毛发看上去格外柔软而闪亮。背景是一片开阔的草地，偶尔点缀着几朵野花，远处隐约可见蓝天和几片白云。透视感鲜明，捕捉小狗奔跑时的动感和四周草地的生机。中景侧面移动视角。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    seed=0, tiled=True,
)
video_type = "original"
if sft_model_path:
    video_type = "full"
elif lora_model_path:
    video_type = "lora"
    
save_video(video, f"video_1_Wan2.1-T2V-1.3B_{video_type}.mp4", fps=15, quality=5)

# Video-to-video
video = VideoData(f"video_1_Wan2.1-T2V-1.3B_{video_type}.mp4", height=480, width=832)
video = pipe(
    prompt="纪实摄影风格画面，一只活泼的小狗戴着黑色墨镜在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，戴着黑色墨镜，两只耳朵立起，神情专注而欢快。阳光洒在它身上，使得毛发看上去格外柔软而闪亮。背景是一片开阔的草地，偶尔点缀着几朵野花，远处隐约可见蓝天和几片白云。透视感鲜明，捕捉小狗奔跑时的动感和四周草地的生机。中景侧面移动视角。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    input_video=video, denoising_strength=0.7,
    seed=1, tiled=True
)

save_video(video, f"video_2_Wan2.1-T2V-1.3B_{video_type}.mp4", fps=15, quality=5)

print("Video generation complete!")
