#!/bin/bash

# ============================================================
# GPU Environment (auto-detect MUSA/CUDA) + FSDP2
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${SCRIPT_DIR}/../setup_env.sh" "${NUM_GPUS_PER_NODE}"

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME="/path/to/datasets/OpenVidHD/videos"
DATASET_META_NAME="/path/to/datasets/OpenVidHD/metadata.csv"

echo "=============================================="
echo "Dataset Configuration"
echo "=============================================="
echo "  - Base path: $DATASET_NAME"
echo "  - Metadata: $DATASET_META_NAME"
echo "=============================================="

source "${PROJECT_ROOT}/.venv/bin/activate"

# 多机训练参数（单机时 NNODES 默认为 1, NODE_RANK 默认为 0）
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export TORCH_MUSA_FSDP2_COMM_TYPE=1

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
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 480 \
  --width 832 \
  --num_frames 81 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 1 \
  --model_id_with_origin_paths "/data/musa_tmp_share/shiyu.yang/models/Wan2.1-T2V-14B:diffusion_pytorch_model*.safetensors,/data/musa_tmp_share/shiyu.yang/models/Wan2.1-T2V-14B:models_t5_umt5-xxl-enc-bf16.pth,/data/musa_tmp_share/shiyu.yang/models/Wan2.1-T2V-14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-14B-full-video" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --max_train_steps 15 \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --enable_hybrid_checkpoint \
  --dataset_num_workers 4 \
  "$@"
