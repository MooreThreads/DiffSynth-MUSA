#!/bin/bash

# ============================================================
# RLinf Wan2.2-TI2V-5B Training from Base Model
#
# Loads the original Wan2.2-TI2V-5B (without action_mlp weights)
# and reinitializes action_mlp1/action_mlp2 with Xavier uniform.
#
# Usage:
#   Single node (8 GPUs):
#     bash full/Wan2.2-TI2V-5B-base.sh
#
#   Multi-node:
#     NNODES=2 NODE_RANK=0 MASTER_ADDR=<PRIMARY_NODE_IP> bash full/Wan2.2-TI2V-5B-base.sh
#     NNODES=2 NODE_RANK=1 MASTER_ADDR=<PRIMARY_NODE_IP> bash full/Wan2.2-TI2V-5B-base.sh
#
#   Override defaults:
#     bash full/Wan2.2-TI2V-5B-base.sh --learning_rate 5e-6 --num_epochs 20
# ============================================================

# ============================================================
# GPU Environment (auto-detect MUSA/CUDA)
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${SCRIPT_DIR}/../setup_env.sh" "${NUM_GPUS_PER_NODE}"

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_BASE_PATH="${DATASET_BASE_PATH:-/path/to/models/RLinf-Wan-LIBERO-Spatial/dataset_reorganized}"
VAL_DATASET_BASE_PATH="${VAL_DATASET_BASE_PATH:-}"

echo "=============================================="
echo "RLinf Wan2.2-TI2V-5B Training (from base model)"
echo "=============================================="
echo "  - Dataset:      $DATASET_BASE_PATH"
echo "  - Val dataset:  ${VAL_DATASET_BASE_PATH:-"(none)"}"
echo "  - Num GPUs:     ${NUM_GPUS_PER_NODE}"
echo "  - Init action MLP: YES (base model has no action_mlp weights)"
echo "=============================================="

source "${PROJECT_ROOT}/.venv/bin/activate"

# MUSA's inductor/Triton backend is incompatible with torch.compile.
# Disable dynamo to run DiTBlock forward in eager mode.
export TORCHDYNAMO_DISABLE=1

# Multi-node parameters (default: single node)
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

# ============================================================
# Model paths — original Wan2.2-TI2V-5B (3 safetensor shards)
# ============================================================
MODEL_DIR="/path/to/models/Wan2.2-TI2V-5B"
MODEL_PATHS="[\
[\"${MODEL_DIR}/diffusion_pytorch_model-00001-of-00003.safetensors\",\
\"${MODEL_DIR}/diffusion_pytorch_model-00002-of-00003.safetensors\",\
\"${MODEL_DIR}/diffusion_pytorch_model-00003-of-00003.safetensors\"],\
\"${MODEL_DIR}/Wan2.2_VAE.pth\"\
]"

# ============================================================
# Training configuration
# ============================================================
TRAIN_SCRIPT="${PROJECT_ROOT}/examples/wanvideo_rlinf/model_training/train.py"
OUTPUT_PATH="${OUTPUT_PATH:-./models/train/Wan2.2-TI2V-5B-base}"

python -m accelerate.commands.accelerate_cli launch \
  --config_file "$ACCELERATE_CONFIG" \
  --num_processes "$((NNODES * NUM_GPUS_PER_NODE))" \
  --num_machines "${NNODES}" \
  --machine_rank "${NODE_RANK}" \
  --main_process_ip "${MASTER_ADDR}" \
  --main_process_port "${MASTER_PORT}" \
  --parallelism_config_dp_replicate_size "${NNODES}" \
  --parallelism_config_dp_shard_size "${NUM_GPUS_PER_NODE}" \
  "$TRAIN_SCRIPT" \
  --model_paths "$MODEL_PATHS" \
  --dataset_base_path "$DATASET_BASE_PATH" \
  --height 256 \
  --width 256 \
  --num_frames 13 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-5 \
  --weight_decay 0.01 \
  --warmup_steps 100 \
  --num_epochs 10 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_PATH" \
  --trainable_models "dit" \
  --save_steps 500 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --dataset_num_workers 4 \
  --recompute_num_layers 0 \
  --extra_inputs "input_image,action" \
  --context_noise_sigma 10 \
  --static_video_prob 0.15 \
  --log_interval 1 \
  --log_with tensorboard \
  --seed 42 \
  --init_action_mlp \
  "$@"
