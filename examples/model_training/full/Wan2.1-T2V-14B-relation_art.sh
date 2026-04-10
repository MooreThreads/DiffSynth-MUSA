#!/bin/bash
# Wan2.1-T2V-14B Training Script for relation_art dataset
# Image-text pair training (num_frames=1 for single frame)
#
# Usage:
#   # Normal training
#   bash Wan2.1-T2V-14B-relation_art.sh
#
#   # With profiler (exit after profiling)
#   bash Wan2.1-T2V-14B-relation_art.sh --profile
<<<<<<< HEAD
#
# Performance Optimization:
#   --recompute_num_layers N: Only apply gradient checkpointing (recompute)
#     to the first N transformer blocks. Remaining blocks execute without
#     recompute, reducing overhead and improving training speed.
#     Example: --recompute_num_layers 4 means only first 4 blocks use recompute.
=======
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e

# ============================================================
# MUSA Environment Configuration
# ============================================================
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH}
export MUSA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
export MUSA_EXECUTION_TIMEOUT=3200000
export ACCELERATOR_BACKEND="musa"
export MCCL_PROTOS=2
export MCCL_ALGOS=1
export MCCL_CHECK_POINTERS=0
export MCCL_IB_GID_INDEX=3
export MUSA_DEVICE_MAX_CONNECTIONS=1
export MUSA_BLOCK_SCHEDULE_MODE=1
export MCCL_BUFFSIZE=20971520
export MCCL_NET_SHARED_BUFFERS=0

export MUSA_USERQ=1
export TORCH_MCCL_AVOID_RECORD_STREAMS=1
export TORCH_MUSA_FSDP2_ENABLE_CE_COMM=1
export TORCH_MUSA_FSDP2_OVERLAP_LEVEL=2
export FSDP_EXPLICIT_PREFETCH_LAYER_NUM=2
export PYTORCH_MUSA_ALLOC_CONF="expandable_segments:True"

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME="/path/to/datasets/mtwan_assets/relaion-art-train"
DATASET_META_NAME="/path/to/datasets/mtwan_assets/datas/converted/relation_art_converted.json"

# ============================================================
# Profiler Configuration (set via environment or --profile flag)
# ============================================================
ENABLE_PROFILE=${PROFILE:-0}

# Parse command line arguments
EXTRA_ARGS=""
for arg in "$@"; do
    if [ "$arg" == "--profile" ]; then
        ENABLE_PROFILE=1
    else
        EXTRA_ARGS="$EXTRA_ARGS $arg"
    fi
done

# Set profiler defaults
PROFILER_WAIT_STEPS=${PROFILER_WAIT_STEPS:-2}
PROFILER_WARMUP_STEPS=${PROFILER_WARMUP_STEPS:-2}
PROFILER_ACTIVE_STEPS=${PROFILER_ACTIVE_STEPS:-2}
PROFILER_SAVE_DIR=${PROFILER_SAVE_DIR:-"./profiler_logs/wan2.1_t2v_14b_relation_art"}

# Build profiler arguments if enabled
if [ "$ENABLE_PROFILE" == "1" ]; then
    PROFILER_ARGS="--profile \
        --profiler_wait_steps $PROFILER_WAIT_STEPS \
        --profiler_warmup_steps $PROFILER_WARMUP_STEPS \
        --profiler_active_steps $PROFILER_ACTIVE_STEPS \
        --profiler_save_dir $PROFILER_SAVE_DIR \
        --exit_after_profiling"

    echo "=============================================="
    echo "Training with Profiler Enabled"
    echo "=============================================="
    echo "Profiler settings:"
    echo "  - Wait steps: $PROFILER_WAIT_STEPS (let training stabilize)"
    echo "  - Warmup steps: $PROFILER_WARMUP_STEPS"
    echo "  - Active steps: $PROFILER_ACTIVE_STEPS"
    echo "  - Total steps before exit: $((PROFILER_WAIT_STEPS + PROFILER_WARMUP_STEPS + PROFILER_ACTIVE_STEPS))"
    echo "  - Output dir: $PROFILER_SAVE_DIR"
    echo ""
    echo "After training, view results with:"
    echo "  tensorboard --logdir=$PROFILER_SAVE_DIR"
    echo "=============================================="
else
    PROFILER_ARGS=""
    echo "=============================================="
    echo "Normal Training Mode"
    echo "=============================================="
    echo "To enable profiler, use: bash $0 --profile"
    echo "Or set: PROFILE=1 bash $0"
    echo "=============================================="
fi

echo "=============================================="
echo "Dataset Configuration"
echo "=============================================="
echo "  - Base path: $DATASET_NAME"
echo "  - Metadata: $DATASET_META_NAME"
echo "=============================================="

source DiffSynth-Studio-musa-patch/.venv/bin/activate

python -m accelerate.commands.accelerate_cli launch \
<<<<<<< HEAD
  --config_file DiffSynth-Studio-musa-patch-2/examples/model_training/full/accelerate_config_fsdp2_mtwan.yaml \
  --num_processes 8 \
  --mixed_precision="bf16" \
  DiffSynth-Studio-musa-patch-2/examples/model_training/train.py \
=======
  --config_file DiffSynth-Studio-musa-patch/examples/model_training/full/accelerate_config_fsdp2_mtwan.yaml \
  --num_processes 8 \
  DiffSynth-Studio-musa-patch/examples/model_training/train.py \
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 256 \
  --width 512 \
  --num_frames 1 \
<<<<<<< HEAD
  --dataset_repeat 1 \
  --gradient_accumulation_steps 4 \
  --model_id_with_origin_paths "/path/to/models/Wan2.1-T2V-14B:diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.1-T2V-14B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.1-T2V-14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 30 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-14B_relation_art" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 8 \
  --recompute_num_layers 4 \
#   --dataset_num_workers 8 \
#   --enable_bucket \
#   --fix_sample_size 256 512 \
=======
  --batch_size 8 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 1 \
  --model_id_with_origin_paths "/path/to/models/Wan2.1-T2V-14B:diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.1-T2V-14B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.1-T2V-14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-14B_relation_art" \
  --trainable_models "dit" \
  --skip_models "image_encoder" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --recompute_num_layers 4 \
>>>>>>> 8eb13e0dae3bf44c4cedf77f9d8ffc97c321e82e
  $PROFILER_ARGS \
  $EXTRA_ARGS

# Print profiler completion message
if [ "$ENABLE_PROFILE" == "1" ]; then
    echo ""
    echo "=============================================="
    echo "Profiling complete!"
    echo "View results with:"
    echo "  tensorboard --logdir=$PROFILER_SAVE_DIR"
    echo "=============================================="
fi
