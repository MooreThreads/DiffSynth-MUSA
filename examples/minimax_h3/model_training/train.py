import argparse
import importlib
import os
import sys
import time
import warnings

import accelerate
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

# Keep all device compatibility changes in the project patch layer.
import diffsynth_musa_patches
from diffsynth_musa_patches.core.data.minimax_h3 import LoadMiniMaxH3Audio
from diffsynth_musa_patches.fsdp.custom_comm import (
    apply_fsdp2_custom_comm_empty_root_compat,
)
from diffsynth_musa_patches.models.minimax_h3_dit import (
    apply_minimax_h3_varlen_attention,
    apply_minimax_h3_deterministic_adaln,
    apply_minimax_h3_fused_swiglu,
    apply_minimax_h3_local_compile,
    apply_minimax_h3_modulation_compile,
    apply_minimax_h3_adaln_proj_compile,
    apply_minimax_h3_norm_modulation_compile,
    apply_minimax_h3_final_layer_compile,
)
from diffsynth_musa_patches.checkpoint.h3_flash_hybrid import (
    apply_h3_flash_hybrid_checkpoint,
)
from diffsynth_musa_patches.diffusion.runner import (
    BF16_PEAK_TFLOPS_PER_DEVICE,
    launch_h3_data_process_task,
    launch_h3_training_task,
)

from diffsynth.core import ModelConfig, UnifiedDataset
from diffsynth.core.data.operators import ToAbsolutePath
from diffsynth.diffusion import (
    DiffusionTrainingModule,
    ModelLogger,
    add_general_config,
    add_video_size_config,
)
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline
import diffsynth.pipelines.minimax_h3_audio_video as _h3_audio_video
_attention = importlib.import_module("diffsynth.core.attention.attention")


apply_fsdp2_custom_comm_empty_root_compat()
apply_minimax_h3_varlen_attention()
_H3_DETERMINISTIC_ADALN = os.environ.get(
    "MINIMAX_H3_DETERMINISTIC_ADALN", "0"
).lower() not in {
    "0", "false", "off", "no"
}
if _H3_DETERMINISTIC_ADALN:
    apply_minimax_h3_deterministic_adaln()
if os.environ.get("MINIMAX_H3_FUSED_SWIGLU", "1").lower() not in {"0", "false", "off"}:
    apply_minimax_h3_fused_swiglu()
if os.environ.get("MINIMAX_H3_COMPILE_MLP", "0").lower() not in {"0", "false", "off"}:
    # Narrow opt-in experiment: compile only the pure tensor MLP subgraph.
    # FSDP2 remains mandatory and attention/packed-sequence boundaries stay
    # outside the compiled region.
    apply_minimax_h3_local_compile()
if os.environ.get("MINIMAX_H3_COMPILE_MODULATION", "1").lower() not in {
    "0", "false", "off"
}:
    # Default narrow compile: only index_select/elementwise modulation helpers
    # are compiled; attention and checkpoint boundaries are unchanged.
    apply_minimax_h3_modulation_compile()
if os.environ.get("MINIMAX_H3_COMPILE_ADALN_PROJ", "1").lower() not in {"0", "false", "off"}:
    # Default compile for the SiLU/Linear/view/chunk AdaLN projection.
    apply_minimax_h3_adaln_proj_compile()
if os.environ.get("MINIMAX_H3_COMPILE_NORM_MODULATION", "1").lower() not in {
    "0", "false", "off"
}:
    # Compile only RMSNorm plus indexed scale/shift; the surrounding block and
    # its attention/checkpoint boundaries remain eager.
    apply_minimax_h3_norm_modulation_compile()
if os.environ.get("MINIMAX_H3_COMPILE_FINAL_LAYER", "1").lower() not in {
    "0", "false", "off"
}:
    # The complete final layer is tensor-only and outside checkpointed blocks.
    apply_minimax_h3_final_layer_compile()


os.environ["TOKENIZERS_PARALLELISM"] = "false"

MINIMAX_H3_FRAME_RATE = 24
MINIMAX_H3_TIME_DIVISION_FACTOR = 17
MINIMAX_H3_TIME_DIVISION_REMAINDER = 5
# Compatibility alias for callers that imported the previous runner constant.
MINIMAX_H3_BF16_PEAK_TFLOPS_PER_DEVICE = BF16_PEAK_TFLOPS_PER_DEVICE


def _h3_sft_generator(pipe, device):
    """Return the rank-local RNG stream owned by this H3 pipeline."""
    seed = int(getattr(pipe, "_h3_seed", 42))
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    generators = getattr(pipe, "_h3_sft_generators", None)
    if generators is None:
        generators = {}
        pipe._h3_sft_generators = generators
    key = str(torch.device(device))
    if key not in generators:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + rank)
        generators[key] = generator
    return generators[key]


def _deterministic_h3_sft_loss(pipe, **inputs):
    """H3 loss whose timestep/video/audio RNG is isolated from global RNG."""
    max_boundary = int(
        inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps)
    )
    min_boundary = int(
        inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps)
    )
    if min_boundary >= max_boundary:
        raise ValueError(
            f"invalid H3 timestep range [{min_boundary}, {max_boundary})"
        )

    cpu_generator = _h3_sft_generator(pipe, "cpu")
    timestep_id = torch.randint(
        min_boundary,
        max_boundary,
        (1,),
        device="cpu",
        generator=cpu_generator,
    )
    timestep_video = pipe.scheduler.timesteps[timestep_id].to(
        dtype=pipe.torch_dtype, device=pipe.device
    )
    timestep_audio = pipe.scheduler_audio.timesteps[timestep_id].to(
        dtype=pipe.torch_dtype, device=pipe.device
    )

    video_input = inputs["input_latents"]
    video_generator = _h3_sft_generator(pipe, video_input.device)
    noise = torch.randn(
        video_input.shape,
        dtype=video_input.dtype,
        device=video_input.device,
        generator=video_generator,
    )
    inputs["video_latents"] = pipe.scheduler.add_noise(
        video_input, noise, timestep_video
    )
    training_target = pipe.scheduler.training_target(
        video_input, noise, timestep_video
    )

    audio_input = inputs["audio_input_latents"]
    audio_generator = _h3_sft_generator(pipe, audio_input.device)
    audio_noise = torch.randn(
        audio_input.shape,
        dtype=audio_input.dtype,
        device=audio_input.device,
        generator=audio_generator,
    )
    inputs["audio_latents"] = pipe.scheduler_audio.add_noise(
        audio_input, audio_noise, timestep_audio
    )
    training_target_audio = pipe.scheduler_audio.training_target(
        audio_input, audio_noise, timestep_audio
    )

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred, noise_pred_audio = pipe.model_fn(
        **models,
        **inputs,
        t_video=1.0
        - float(timestep_video) / pipe.scheduler.num_train_timesteps,
        t_audio=1.0
        - float(timestep_audio) / pipe.scheduler_audio.num_train_timesteps,
        device=pipe.device,
    )
    loss = F.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep_video)
    loss_audio = F.mse_loss(
        noise_pred_audio.float(), training_target_audio.float()
    )
    loss_audio = loss_audio * pipe.scheduler_audio.training_weight(timestep_audio)
    return loss + loss_audio


def _encode_audio_waveform_without_torchaudio(pipe, waveform, sample_rate):
    """MUSA-safe replacement for DiffSynth 2.1.0's torchaudio helper."""

    pipe.load_models_to_device(("audio_vae",))
    if waveform.dim() == 3:
        waveform = waveform.squeeze(0)
    if waveform.dim() != 2:
        raise ValueError(f"expected audio waveform [C, L], got {list(waveform.shape)}")
    waveform = waveform.float()
    target_rate = int(getattr(pipe.audio_vae, "sample_rate", 32000))
    if int(sample_rate) != target_rate:
        # This branch is deliberately CPU-only. The normal FL2VA sample is
        # decoded at 32 kHz and never enters it.
        target_length = round(waveform.shape[-1] * target_rate / int(sample_rate))
        waveform = F.interpolate(
            waveform.unsqueeze(0), size=target_length, mode="linear", align_corners=False
        ).squeeze(0)
    if waveform.shape[0] < 2:
        waveform = waveform.repeat((2 + waveform.shape[0] - 1) // waveform.shape[0], 1)
    return pipe.audio_vae.encode_audio(
        waveform[:2].to(pipe.device), dtype=pipe.torch_dtype
    )


# Keep this compatibility fix local to the H3 entry point; Wan does not import
# this module and its audio path remains untouched.
_h3_audio_video._encode_audio_waveform = _encode_audio_waveform_without_torchaudio


_original_flash_attention_2 = _attention.flash_attention_2


def _musa_safe_flash_attention_2(*args, **kwargs):
    # MUSA flash-attention 2 rejects the H3 audio VAE's 32-wide heads.  Use
    # native SDPA only for unsupported head sizes and retain flash attention
    # for the normal 64..192 head dimensions.
    q = args[0]
    if int(q.shape[-1]) < 64 or int(q.shape[-1]) > 192:
        kwargs.pop("window_size", None)
        return _attention.torch_sdpa(*args, **kwargs)
    return _original_flash_attention_2(*args, **kwargs)


_attention.flash_attention_2 = _musa_safe_flash_attention_2


class MiniMaxH3TrainingModule(DiffusionTrainingModule):
    """DiffSynth 2.1.0's official H3 SFT module with local-path support."""

    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        processor_path=None,
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules="",
        lora_rank=32,
        lora_checkpoint=None,
        preset_lora_path=None,
        preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        template_model_id_or_path=None,
        resume_from_checkpoint=None,
        remove_prefix_in_ckpt=None,
        silent_on_missing_audio=False,
        device="cpu",
        task="sft",
    ):
        super().__init__()
        if not use_gradient_checkpointing:
            warnings.warn("MiniMax-H3 full training requires gradient checkpointing; enabling it.")
            use_gradient_checkpointing = True

        model_configs = self.parse_model_configs(
            model_paths,
            model_id_with_origin_paths,
            fp8_models=fp8_models,
            offload_models=offload_models,
            device=device,
        )
        pipe_kwargs = {}
        if processor_path is not None:
            processor_config = self.parse_path_or_model_id(processor_path)
            if processor_config.path is not None:
                pipe_kwargs["processor_config"] = ModelConfig(path=processor_config.path)
            else:
                pipe_kwargs["processor_config"] = ModelConfig(
                    model_id=processor_config.model_id,
                    origin_file_pattern=processor_config.origin_file_pattern,
                )
        self.pipe = MiniMaxH3Pipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            **pipe_kwargs,
        )
        # DiffSynth 2.1.0 wheels shipped with the H3 model/pipeline files from
        # before these two conditioning defaults became pipeline attributes.
        # Keep the official values here so both 2.1.0 wheel variants work.
        if not hasattr(self.pipe, "imgvid_cond_noise_aug"):
            self.pipe.imgvid_cond_noise_aug = 0.999
        if not hasattr(self.pipe, "audio_cond_noise_aug"):
            self.pipe.audio_cond_noise_aug = 1.0
        self.pipe = self.load_training_template_model(
            self.pipe,
            template_model_id_or_path,
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
        )
        self.pipe = self.split_pipeline_units(
            task,
            self.pipe,
            trainable_models,
            lora_base_model,
            remove_unnecessary_params=True,
            force_remove_params_shared=("video_latents", "audio_latents"),
            force_remove_params_nega=("prompt_embeds", "text_token_tags", "packed"),
        )
        # Explicit opt-in experiment. Keep the default H3 checkpoint path
        # unchanged and wrap blocks before Accelerate/FSDP preparation.
        apply_h3_flash_hybrid_checkpoint(self.pipe.dit)
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models,
            lora_base_model,
            lora_target_modules,
            lora_rank,
            lora_checkpoint,
            preset_lora_path,
            preset_lora_model,
            task=task,
        )
        self.pipe.scheduler_audio.set_timesteps(1000, training=True)

        self.silent_on_missing_audio = silent_on_missing_audio
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *inputs: inputs,
            "sft": lambda pipe, shared, positive, negative: _deterministic_h3_sft_loss(
                pipe, **shared, **positive
            ),
            "sft:train": lambda pipe, shared, positive, negative: _deterministic_h3_sft_loss(
                pipe, **shared, **positive
            ),
        }

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        """Export LoRA weights without leaking activation-checkpoint wrappers.

        PyTorch's checkpoint wrapper removes ``._checkpoint_wrapped_module``
        from state-dict keys, while ``named_parameters()`` keeps it.  Normalize
        the trainable names before filtering so hybrid-checkpointed H3 blocks
        are not silently omitted from LoRA checkpoints.
        """
        wrapper_prefix = "._checkpoint_wrapped_module"
        trainable_param_names = {
            name.replace(wrapper_prefix, "")
            for name, param in self.named_parameters()
            if param.requires_grad
        }
        state_dict = {
            name: param
            for name, param in state_dict.items()
            if name in trainable_param_names
        }
        if remove_prefix is not None:
            state_dict = {
                name[len(remove_prefix):] if name.startswith(remove_prefix) else name: param
                for name, param in state_dict.items()
            }
        return state_dict

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        keyframes, keyframe_indices = [], []
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                keyframes.append(data["video"][0])
                keyframe_indices.append(0)
            elif extra_input == "end_image":
                keyframes.append(data["video"][-1])
                keyframe_indices.append(-1)
            else:
                inputs_shared[extra_input] = data[extra_input]
        if keyframes:
            inputs_shared["keyframes"] = keyframes
            inputs_shared["keyframe_indices"] = keyframe_indices
        if (
            self.silent_on_missing_audio
            and "input_audio" in extra_inputs
            and inputs_shared.get("input_audio") is None
        ):
            samples = 800 * round(len(data["video"]) / MINIMAX_H3_FRAME_RATE * 40)
            inputs_shared["input_audio"] = (torch.zeros((2, samples)), 32000)
        return inputs_shared

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "keyframes": None,
            "keyframe_indices": None,
            "references": None,
            "ref_image_short_edge": 2048,
            "ref_video_short_edge": 768,
            "ref_video_max_pixels": 768 * 1344,
            "imgvid_cond_noise_aug": self.pipe.imgvid_cond_noise_aug,
            "audio_cond_noise_aug": self.pipe.audio_cond_noise_aug,
            "cfg_scale": 1,
            "seed": 42,
            "rand_device": "cpu",
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        if self.task not in ("sft", "sft:train"):
            return self.task_to_loss[self.task](self.pipe, *inputs)

        packed = next(
            (
                branch["packed"]
                for branch in inputs
                if isinstance(branch, dict) and "packed" in branch
            ),
            None,
        )
        if packed is None or int(packed.get("seq_len", 0)) <= 0:
            raise RuntimeError("H3 MFU requires a positive runtime packed sequence length.")
        self._mfu_sequence_length = int(packed["seq_len"])

        original_model_fn = self.pipe.model_fn

        def timed_model_fn(*args, **kwargs):
            diffsynth_musa_patches.synchronize_if_needed()
            dit_fwd_start = time.perf_counter()
            output = original_model_fn(*args, **kwargs)
            diffsynth_musa_patches.synchronize_if_needed()
            self._dit_fwd_time = time.perf_counter() - dit_fwd_start
            return output

        self.pipe.model_fn = timed_model_fn
        try:
            return self.task_to_loss[self.task](self.pipe, *inputs)
        finally:
            self.pipe.model_fn = original_model_fn


def minimax_h3_parser():
    parser = argparse.ArgumentParser(description="MiniMax-H3 full DiT training on CUDA or MUSA.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--processor_path", type=str, default=None)
    parser.add_argument("--initialize_model_on_cpu", action="store_true")
    parser.add_argument("--silent_on_missing_audio", action="store_true")
    parser.add_argument("--max_train_steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable_profiling", action="store_true")
    return parser


def main():
    args = minimax_h3_parser().parse_args()
    if args.num_frames % MINIMAX_H3_TIME_DIVISION_FACTOR != MINIMAX_H3_TIME_DIVISION_REMAINDER:
        raise ValueError(
            f"--num_frames must be 17n+5 (for example 39, 56, 124), got {args.num_frames}."
        )
    if args.max_train_steps < 1:
        raise ValueError("--max_train_steps must be positive.")

    # Seed before Accelerator, model construction, and DataLoader creation so
    # repeated launches consume the same model/data/noise/timestep RNG streams.
    set_seed(args.seed)
    print(f"[Seed] Setting random seed to {args.seed} for reproducibility", flush=True)

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(
                find_unused_parameters=args.find_unused_parameters
            )
        ],
    )
    video_processor = UnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=32,
        width_division_factor=32,
        num_frames=args.num_frames,
        time_division_factor=MINIMAX_H3_TIME_DIVISION_FACTOR,
        time_division_remainder=MINIMAX_H3_TIME_DIVISION_REMAINDER,
        frame_rate=MINIMAX_H3_FRAME_RATE,
        fix_frame_rate=True,
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=video_processor,
        special_operator_map={
            "input_audio": ToAbsolutePath(args.dataset_base_path)
            >> LoadMiniMaxH3Audio(
                num_frames=args.num_frames,
                time_division_factor=MINIMAX_H3_TIME_DIVISION_FACTOR,
                time_division_remainder=MINIMAX_H3_TIME_DIVISION_REMAINDER,
                frame_rate=MINIMAX_H3_FRAME_RATE,
                fix_frame_rate=True,
            ),
        },
    )
    model = MiniMaxH3TrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        processor_path=args.processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        template_model_id_or_path=args.template_model_id_or_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        silent_on_missing_audio=args.silent_on_missing_audio,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
    )
    # Loss generators are created lazily on the actual latent devices.
    model.pipe._h3_seed = int(args.seed)
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
    )
    launcher_map = {
        "sft:data_process": launch_h3_data_process_task,
        "sft": launch_h3_training_task,
        "sft:train": launch_h3_training_task,
    }
    try:
        launcher = launcher_map[args.task]
    except KeyError as error:
        raise ValueError(f"Unsupported task: {args.task}") from error
    launcher(accelerator, dataset, model, model_logger, args)


if __name__ == "__main__":
    main()
