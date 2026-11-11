#!/bin/bash

# ============================================================
# Benchmark training with random weights (no model download)
#
# Same model architecture as Wan2.1-T2V-14B, but initialized
# with random weights so no checkpoint download is needed.
# Use this to verify training throughput quickly.
#
# To benchmark other architectures, change --model_arch:
#   1.3b               Wan2.1-T2V-1.3B
#   14b                Wan2.1-T2V-14B
#   14b-i2v            Wan2.1-I2V-14B-480P / 720P
#   1.3b-fun-inp       Wan2.1-Fun-1.3B-InP
#   1.3b-fun-ctrl      Wan2.1-Fun-1.3B-Control
#   14b-fun-inp        Wan2.1-Fun-14B-InP
#   14b-fun-ctrl       Wan2.1-Fun-14B-Control
#   1.3b-fun-v1.1-inp  Wan2.1-Fun-V1.1-1.3B-InP
#   1.3b-fun-v1.1-ctrl Wan2.1-Fun-V1.1-1.3B-Control
#   1.3b-fun-v1.1-cam  Wan2.1-Fun-V1.1-1.3B-Control-Camera
#   14b-fun-v1.1-inp   Wan2.1-Fun-V1.1-14B-InP / Wan2.2-Animate-14B
#   14b-fun-v1.1-ctrl  Wan2.1-Fun-V1.1-14B-Control
#   14b-fun-v1.1-cam   Wan2.1-Fun-V1.1-14B-Control-Camera
#   14b-flf2v          Wan2.1-FLF2V-14B-720P
#   14b-wan2.2         Wan2.2-T2V-A14B
#   14b-i2v-wan2.2     Wan2.2-I2V-A14B
#   14b-fun-wan2.2-ctrl  Wan2.2-Fun-A14B-Control
#   14b-fun-wan2.2-cam   Wan2.2-Fun-A14B-Control-Camera
#   5b-ti2v            Wan2.2-TI2V-5B
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${SCRIPT_DIR}/../setup_env.sh" "${NUM_GPUS_PER_NODE}"

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME="${DATASET_NAME:-/path/to/datasets/demo_video_dataset/videos}"
DATASET_META_NAME="${DATASET_META_NAME:-/path/to/datasets/demo_video_dataset/metadata.csv}"

# Default architecture: same as Wan2.1-T2V-14B. Override with MODEL_ARCH env var.
MODEL_ARCH="${MODEL_ARCH:-14b}"

echo "=============================================="
echo "Benchmark: ${MODEL_ARCH} architecture"
echo "  (random weights, no pretrained download)"
echo "=============================================="
echo "  - Base path: $DATASET_NAME"
echo "  - Metadata: $DATASET_META_NAME"
echo "  - Arch:     $MODEL_ARCH"
echo "=============================================="

source "${PROJECT_ROOT}/.venv/bin/activate"

export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

python -m accelerate.commands.accelerate_cli launch \
  --config_file "$ACCELERATE_CONFIG" \
  --num_processes "$((NNODES * NUM_GPUS_PER_NODE))" \
  --num_machines "${NNODES}" \
  --machine_rank "${NODE_RANK}" \
  --main_process_ip "${MASTER_ADDR}" \
  --main_process_port "${MASTER_PORT}" \
  --mixed_precision="bf16" \
  --parallelism_config_dp_replicate_size "${NNODES}" \
  --parallelism_config_dp_shard_size "${NUM_GPUS_PER_NODE}" \
  "${PROJECT_ROOT}/examples/wanvideo/model_training/train.py" \
  --skip_pretrained_weights \
  --model_arch "$MODEL_ARCH" \
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 480 \
  --width 832 \
  --num_frames 81 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-5 \
  --num_epochs 1 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/benchmark-random-weights-${MODEL_ARCH}" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --log_interval 1 \
  --seed 42 \
  --dataset_num_workers 4 \
  "$@"
