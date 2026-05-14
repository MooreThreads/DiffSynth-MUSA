#!/bin/bash

# ============================================================
# GPU Environment (auto-detect MUSA/CUDA) + FSDP2
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${SCRIPT_DIR}/../setup_env.sh" "${NUM_GPUS_PER_NODE}" deepseed

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME="/path/to/datasets/Tom-and-Jerry-VideoGeneration-Dataset/videos"
DATASET_META_NAME="/path/to/datasets/Tom-and-Jerry-VideoGeneration-Dataset/metadata.csv"

echo "=============================================="
echo "Dataset Configuration"
echo "=============================================="
echo "  - Base path: $DATASET_NAME"
echo "  - Metadata: $DATASET_META_NAME"
echo "=============================================="

source "${PROJECT_ROOT}/DiffSynth-Studio-musa-patch/.venv/bin/activate"

# 多机训练参数（单机时 NNODES 默认为 1, NODE_RANK 默认为 0）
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
  "${PROJECT_ROOT}/DiffSynth-Studio-musa-patch/examples/wanvideo/model_training/train.py" \
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 352 \
  --width 640 \
  --num_frames 33 \
  --model_id_with_origin_paths "/path/to/models/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --trainable_models "dit" \
  --initialize_model_on_cpu \
  --dataset_num_workers 4 \
  --output_path "./models/datasets/disney_vae_text_encoder_cache" \
  --task "sft:data_process" \
  "$@"
