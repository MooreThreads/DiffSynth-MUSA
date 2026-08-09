import argparse
import functools
import importlib
import json
import os
import random
import sys
import time
import warnings

import accelerate
import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from tqdm import tqdm


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

# Keep all device compatibility changes in the project patch layer.
import diffsynth_musa_patches
from diffsynth_musa_patches.core.data.minimax_h3 import LoadMiniMaxH3Audio
from diffsynth_musa_patches.fsdp.shard_minimax_h3_text_encoder_fsdp2 import (
    shard_minimax_h3_text_encoder_fsdp2,
)
from diffsynth_musa_patches.models.minimax_h3_dit import (
    apply_minimax_h3_varlen_attention,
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
    MFUAccumulator,
)
from diffsynth_musa_patches.model_flops import minimax_h3_dit_flops
from diffsynth_musa_patches.optim import create_adamw
from diffsynth_musa_patches.profiling import maybe_enable_profiling

from diffsynth.core import ModelConfig, UnifiedDataset
from diffsynth.core.data.operators import ToAbsolutePath
from diffsynth.diffusion import (
    DiffusionTrainingModule,
    FlowMatchSFTMiniMaxH3AudioVideoLoss,
    ModelLogger,
    add_general_config,
    add_video_size_config,
)
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline
import diffsynth.pipelines.minimax_h3_audio_video as _h3_audio_video
_attention = importlib.import_module("diffsynth.core.attention.attention")


apply_minimax_h3_varlen_attention()
if os.environ.get("MINIMAX_H3_FUSED_SWIGLU", "1").lower() not in {"0", "false", "off"}:
    apply_minimax_h3_fused_swiglu()
if os.environ.get("MINIMAX_H3_COMPILE_MLP", "0").lower() not in {"0", "false", "off"}:
    # Narrow opt-in experiment: compile only the pure tensor MLP subgraph.
    # FSDP2 remains mandatory and attention/packed-sequence boundaries stay
    # outside the compiled region.
    apply_minimax_h3_local_compile()
if os.environ.get("MINIMAX_H3_COMPILE_MODULATION", "1").lower() not in {"0", "false", "off"}:
    # Default narrow compile: only index_select/elementwise modulation helpers
    # are compiled; attention and checkpoint boundaries are unchanged.
    apply_minimax_h3_modulation_compile()
if os.environ.get("MINIMAX_H3_COMPILE_ADALN_PROJ", "1").lower() not in {"0", "false", "off"}:
    # Default compile for the SiLU/Linear/view/chunk AdaLN projection.
    apply_minimax_h3_adaln_proj_compile()
if os.environ.get("MINIMAX_H3_COMPILE_NORM_MODULATION", "1").lower() not in {"0", "false", "off"}:
    # Compile only RMSNorm plus indexed scale/shift; the surrounding block and
    # its attention/checkpoint boundaries remain eager.
    apply_minimax_h3_norm_modulation_compile()
if os.environ.get("MINIMAX_H3_COMPILE_FINAL_LAYER", "1").lower() not in {"0", "false", "off"}:
    # The complete final layer is tensor-only and outside checkpointed blocks.
    apply_minimax_h3_final_layer_compile()


os.environ["TOKENIZERS_PARALLELISM"] = "false"

MINIMAX_H3_FRAME_RATE = 24
MINIMAX_H3_TIME_DIVISION_FACTOR = 17
MINIMAX_H3_TIME_DIVISION_REMAINDER = 5
# Compatibility alias for callers that imported the previous runner constant.
MINIMAX_H3_BF16_PEAK_TFLOPS_PER_DEVICE = BF16_PEAK_TFLOPS_PER_DEVICE


def _seed_dataloader_worker(worker_id, base_seed):
    worker_seed = int(base_seed) + int(worker_id)
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32))
    torch.manual_seed(worker_seed)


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
            "sft": lambda pipe, shared, positive, negative: FlowMatchSFTMiniMaxH3AudioVideoLoss(
                pipe, **shared, **positive
            ),
            "sft:train": lambda pipe, shared, positive, negative: FlowMatchSFTMiniMaxH3AudioVideoLoss(
                pipe, **shared, **positive
            ),
        }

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


def _make_device_mesh(accelerator):
    world_size = torch.distributed.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    num_nodes = world_size // local_world_size
    device_type = "musa" if diffsynth_musa_patches.IS_MUSA else "cuda"
    if num_nodes > 1:
        return torch.distributed.DeviceMesh(
            device_type,
            torch.arange(world_size).reshape(num_nodes, local_world_size),
            mesh_dim_names=("replicate", "shard"),
        )
    return torch.distributed.DeviceMesh(device_type, list(range(world_size)))


def launch_h3_data_process_task(accelerator, dataset, model, model_logger, args):
    """Run frozen encoders with Qwen always sharded by manual FSDP2."""

    if not torch.distributed.is_initialized():
        raise RuntimeError("MiniMax-H3 Qwen preprocessing requires a distributed process group.")
    mesh = _make_device_mesh(accelerator)
    text_encoder = model.pipe.text_encoder
    # FSDP2 is mandatory for the frozen 32B Qwen encoder.  torch.compile is
    # optional and currently fails on MUSA when embedding sees DTensor weights.
    compile_text_encoder = os.environ.get("MINIMAX_H3_COMPILE_TEXT_ENCODER", "0") != "0"
    if compile_text_encoder:
        print("[Qwen] Applying torch.compile before manual FSDP2 sharding.", flush=True)
        text_encoder = torch.compile(text_encoder)
    else:
        print("[Qwen] torch.compile disabled; manual FSDP2 remains enabled.", flush=True)
    text_encoder = shard_minimax_h3_text_encoder_fsdp2(text_encoder, mesh, torch.bfloat16)
    text_encoder.to(accelerator.device)
    model.pipe.text_encoder = text_encoder
    model.pipe.video_vae.to(accelerator.device)
    model.pipe.audio_vae.to(accelerator.device)
    model.pipe.device = accelerator.device
    model.eval()

    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        shuffle=False,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        collate_fn=lambda batch: batch[0],
        num_workers=args.dataset_num_workers,
    )
    for data_id, data in enumerate(tqdm(dataloader, disable=not accelerator.is_local_main_process)):
        with torch.no_grad():
            output = model(data)
        rank_dir = os.path.join(model_logger.output_path, str(accelerator.process_index))
        os.makedirs(rank_dir, exist_ok=True)
        save_path = os.path.join(rank_dir, f"{data_id}.pth")
        torch.save(output, save_path)
        print(f"[DataProcess][rank={accelerator.process_index}] saved {save_path}", flush=True)
    accelerator.wait_for_everyone()


def launch_h3_training_task(accelerator, dataset, model, model_logger, args):
    """Train the H3 DiT through the distributed backend selected by Accelerate."""

    os.makedirs(args.output_path, exist_ok=True)
    if accelerator.is_main_process:
        with open(os.path.join(args.output_path, "training_args.json"), "w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2, ensure_ascii=False, default=str)

    # FusedAdamW avoids the regular AdamW foreach path that previously OOMed
    # this 33B FSDP2 run in torch._foreach_sqrt. Its API has no foreach kwarg;
    # foreach=False applies only if the fused MUSA optimizer is unavailable.
    optimizer = create_adamw(
        model.trainable_modules(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        use_musa_fused=diffsynth_musa_patches.IS_MUSA,
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader_generator = torch.Generator()
    dataloader_generator.manual_seed(args.seed)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        collate_fn=lambda batch: batch[0],
        num_workers=args.dataset_num_workers,
        generator=dataloader_generator,
        worker_init_fn=functools.partial(_seed_dataloader_worker, base_seed=args.seed),
    )

    dit_model = model.pipe.dit
    hidden_size = int(dit_model.hidden_size)
    ffn_hidden_size = int(dit_model.blocks[0].mlp.fc1.out_features // 2)
    num_layers = len(dit_model.blocks)
    mfu_accumulator = MFUAccumulator()
    if accelerator.is_main_process:
        print(
            "[MFUConfig] "
            f"hidden_size={hidden_size}, ffn_hidden_size={ffn_hidden_size}, "
            f"num_layers={num_layers}, factor=3, "
            f"peak_per_device={BF16_PEAK_TFLOPS_PER_DEVICE:.1f} TFLOPS, "
            "sequence_length=runtime_packed_seq_len, "
            "time_basis=dit_forward_backward_only",
            flush=True,
        )
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )
    accelerator.unwrap_model(model).pipe.device = accelerator.device

    log_file = None
    if accelerator.is_main_process:
        log_path = os.path.join(args.output_path, "log.csv")
        log_file = open(log_path, "a", encoding="utf-8")
        log_file.write(
            "optimization_step,loss,step_time_s,dit_fwd_bwd_time_s,"
            "sequence_lengths,micro_steps,mfu_percent\n"
        )
        log_file.flush()
        print(f"[TrainingLog] {log_path}", flush=True)

    global_step = 0
    accumulated_sequence_lengths = []
    progress = tqdm(total=args.max_train_steps, desc="Optimization steps", disable=not accelerator.is_local_main_process)
    optimization_step_start = time.perf_counter()
    with maybe_enable_profiling(args, global_step) as profiler:
        for epoch_id in range(args.num_epochs):
            for data in dataloader:
                with accelerator.accumulate(model):
                    loss = model({}, inputs=data) if dataset.load_from_cache else model(data)
                    unwrapped_model = accelerator.unwrap_model(model)
                    dit_fwd_time = getattr(unwrapped_model, "_dit_fwd_time", None)
                    sequence_length = int(
                        getattr(unwrapped_model, "_mfu_sequence_length", 0)
                    )
                    if dit_fwd_time is None or sequence_length <= 0:
                        raise RuntimeError(
                            "H3 MFU metadata is missing after the DiT forward pass."
                        )
                    diffsynth_musa_patches.synchronize_if_needed()
                    dit_bwd_start = time.perf_counter()
                    accelerator.backward(loss)
                    diffsynth_musa_patches.synchronize_if_needed()
                    dit_bwd_time = time.perf_counter() - dit_bwd_start
                    mfu_accumulator.add(
                        minimax_h3_dit_flops(
                            sequence_length,
                            hidden_size,
                            ffn_hidden_size,
                            num_layers,
                        ),
                        dit_fwd_time + dit_bwd_time,
                    )
                    accumulated_sequence_lengths.append(sequence_length)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                if profiler is not None:
                    profiler.step()

                if accelerator.sync_gradients:
                    gathered = accelerator.gather(loss.detach().float().reshape(1))
                    loss_value = gathered.mean().item()
                    global_step += 1
                    step_time = time.perf_counter() - optimization_step_start
                    optimization_step_start = time.perf_counter()
                    mfu_metrics = mfu_accumulator.snapshot()
                    mfu = mfu_metrics.mfu
                    sequence_lengths = "|".join(
                        str(length) for length in accumulated_sequence_lengths
                    )
                    if accelerator.is_main_process:
                        print(
                            f"[OptimizationStep] step={global_step} loss={loss_value:.8f} "
                            f"step_time_s={step_time:.3f} "
                            f"dit_fwd_bwd_time_s={mfu_metrics.dit_fwd_bwd_time_s:.3f} "
                            f"sequence_lengths={sequence_lengths} "
                            f"mfu={mfu * 100:.4f}%",
                            flush=True,
                        )
                        log_file.write(
                            f"{global_step},{loss_value:.8f},{step_time:.3f},"
                            f"{mfu_metrics.dit_fwd_bwd_time_s:.3f},{sequence_lengths},"
                            f"{mfu_metrics.micro_steps},{mfu_metrics.mfu_percent:.4f}\n"
                        )
                        log_file.flush()
                    mfu_accumulator.reset()
                    accumulated_sequence_lengths = []
                    progress.update(1)
                    if global_step >= args.max_train_steps:
                        break
            if global_step >= args.max_train_steps:
                break

    progress.close()
    if log_file is not None:
        log_file.close()
    if global_step != args.max_train_steps:
        raise RuntimeError(
            f"Training ended after {global_step} optimization steps; expected {args.max_train_steps}."
        )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(f"[TrainingSuccess] completed {global_step} optimization steps", flush=True)
    accelerator.end_training()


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
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
    )
    if args.task == "sft:data_process":
        launch_h3_data_process_task(accelerator, dataset, model, model_logger, args)
    elif args.task in ("sft", "sft:train"):
        launch_h3_training_task(accelerator, dataset, model, model_logger, args)
    else:
        raise ValueError(f"Unsupported task: {args.task}")


if __name__ == "__main__":
    main()
