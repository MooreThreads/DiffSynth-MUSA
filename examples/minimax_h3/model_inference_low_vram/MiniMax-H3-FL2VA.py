import os
import sys

import torch
from PIL import Image


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

# Apply the project-local device/VRAM compatibility patches before importing
# DiffSynth.  This is the same import order used by the MUSA Wan examples.
import diffsynth_musa_patches

from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig


def _import_video_audio_writer():
    try:
        from diffsynth.utils.data.audio_video import write_video_audio
        return write_video_audio
    except OSError as error:
        # The host's CPU torchaudio wheel has an ABI mismatch with MUSA Torch.
        # The official muxer only needs this small tensor-only helper, so avoid
        # replacing either Torch package and keep the workaround local here.
        if "libtorchaudio" not in str(error):
            raise
        import types

        sys.modules.pop("diffsynth.utils.data.audio_video", None)
        audio_compat = types.ModuleType("diffsynth.utils.data.audio")

        def convert_to_stereo(audio_tensor):
            if audio_tensor.size(-2) == 1:
                repeats = (1, 2, 1) if audio_tensor.dim() == 3 else (2, 1)
                return audio_tensor.repeat(*repeats)
            return audio_tensor

        audio_compat.convert_to_stereo = convert_to_stereo
        sys.modules["diffsynth.utils.data.audio"] = audio_compat
        from diffsynth.utils.data.audio_video import write_video_audio
        return write_video_audio


write_video_audio = _import_video_audio_writer()


MODEL_ROOT = os.environ.get("MINIMAX_H3_MODEL_ROOT", "/path/to/models/MiniMax-H3/FL2VA")
DATASET_ROOT = os.environ.get(
    "MINIMAX_H3_DATASET_ROOT",
    "/path/to/datasets/diffsynth_example_dataset/minimax_h3/MiniMax-H3-FL2VA",
)
OUTPUT_DIR = os.environ.get("MINIMAX_H3_OUTPUT_DIR", os.getcwd())


def _env_flag(name, default=True):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "off", "no"}


def _target_device():
    if diffsynth_musa_patches.IS_MUSA:
        return "musa:1"
    if torch.cuda.is_available():
        return "cuda:0"
    raise RuntimeError("MiniMax-H3 inference requires a MUSA or CUDA accelerator.")


def _total_vram_gib(device):
    if str(device).startswith("musa"):
        return torch.musa.mem_get_info(device)[1] / (1024**3)
    return torch.cuda.mem_get_info(device)[1] / (1024**3)


def _require_local_inputs():
    required = (
        "text_encoder/model*.safetensors",
        "transformer/model*.safetensors",
        "video_vae/source/model.safetensors",
        "audio_vae/model.safetensors",
        "processor/tokenizer.json",
    )
    import glob

    missing = [pattern for pattern in required if not glob.glob(os.path.join(MODEL_ROOT, pattern))]
    if missing:
        raise FileNotFoundError(f"Incomplete MiniMax-H3 checkpoint under {MODEL_ROOT}: {missing}")


def _apply_musa_attention_compat():
    """Keep FlashAttention for H3 DiT, but use SDPA for audio-VAE head_dim=32."""
    if not diffsynth_musa_patches.IS_MUSA:
        return
    import importlib

    attention = importlib.import_module("diffsynth.core.attention.attention")

    original_flash_attention_2 = attention.flash_attention_2

    def musa_safe_flash_attention_2(*args, **kwargs):
        q = args[0]
        if int(q.shape[-1]) < 64 or int(q.shape[-1]) > 192:
            kwargs.pop("window_size", None)
            return attention.torch_sdpa(*args, **kwargs)
        return original_flash_attention_2(*args, **kwargs)

    attention.flash_attention_2 = musa_safe_flash_attention_2


_require_local_inputs()
_apply_musa_attention_compat()
target_device = _target_device()
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Low-VRAM inference: unused weights are mapped from disk instead of staying in
# host memory.  Computation and preparation still happen in BF16 on MUSA/CUDA.
vram_config = {
    "offload_dtype": "disk",
    "offload_device": "disk",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": target_device,
    "computation_dtype": torch.bfloat16,
    "computation_device": target_device,
}
pipe = MiniMaxH3Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device=target_device,
    model_configs=[
        ModelConfig(model_id=MODEL_ROOT, origin_file_pattern="text_encoder/model*.safetensors", skip_download=True, **vram_config),
        ModelConfig(model_id=MODEL_ROOT, origin_file_pattern="transformer/model*.safetensors", skip_download=True, **vram_config),
        ModelConfig(model_id=MODEL_ROOT, origin_file_pattern="video_vae/source/model.safetensors", skip_download=True, **vram_config),
        ModelConfig(model_id=MODEL_ROOT, origin_file_pattern="audio_vae/model.safetensors", skip_download=True, **vram_config),
    ],
    processor_config=ModelConfig(
        model_id=MODEL_ROOT, origin_file_pattern="processor/", skip_download=True
    ),
    vram_limit=_total_vram_gib(target_device) - 2,
)

height = int(os.environ.get("MINIMAX_H3_HEIGHT", "480"))
width = int(os.environ.get("MINIMAX_H3_WIDTH", "832"))
num_frames = int(os.environ.get("MINIMAX_H3_NUM_FRAMES", "124"))
num_inference_steps = int(os.environ.get("MINIMAX_H3_INFERENCE_STEPS", "50"))

# Text -> Video + Audio
if _env_flag("MINIMAX_H3_RUN_T2VA"):
    prompt = "A girl is very happy, she is speaking in english: “I enjoy working with Diffsynth-Studio, it's a perfect framework.”"
    video, audio = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        seed=0,
    )
    write_video_audio(
        video=video,
        audio=audio,
        output_path=os.path.join(OUTPUT_DIR, "t2va.mp4"),
        fps=24,
        audio_sample_rate=32000,
    )

# Text + First Frame + Last Frame -> Video + Audio
if _env_flag("MINIMAX_H3_RUN_FL2VA"):
    first_path = os.path.join(DATASET_ROOT, "first.png")
    last_path = os.path.join(DATASET_ROOT, "last.png")
    if not os.path.isfile(first_path) or not os.path.isfile(last_path):
        raise FileNotFoundError(
            f"FL2VA keyframes are missing; expected {first_path} and {last_path}"
        )
    first_frame = Image.open(first_path).convert("RGB")
    last_frame = Image.open(last_path).convert("RGB")
    prompt = "室内家庭争吵短剧场景，竖屏短剧质感，真实真人表演，中式家庭/小饭馆室内环境，暖色灯光，背景有红色装饰和书法字幅，浅景深，情绪强烈，剪辑节奏紧凑。表演要求：真实短剧表演风格，不要夸张舞台腔。男人的语气是愤怒、委屈、急切的反驳，他说“你到底想干什么？”；中老年女性的语气是尖锐、强势、咄咄逼人的质问，她说“你必须赔钱！”。两人之间有强烈对峙感，节奏逐步升级。画面风格：竖屏9:16，手机短剧质感，真人实拍感，浅景深，室内暖光，中近景为主，频繁正反打剪辑，背景保持生活化，不要科幻、不要古装、不要动画感。画面中不要出现任何字幕、文字、平台水印或贴片。 "
    video, audio = pipe(
        prompt=prompt,
        height=width,
        width=height,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        seed=0,
        keyframes=[first_frame, last_frame],
        keyframe_indices=[0, -1],
    )
    write_video_audio(
        video=video,
        audio=audio,
        output_path=os.path.join(OUTPUT_DIR, "fl2va.mp4"),
        fps=24,
        audio_sample_rate=32000,
    )

print(f"MiniMax-H3 low-VRAM inference complete. Outputs: {OUTPUT_DIR}")
