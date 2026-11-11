#!/bin/bash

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
DATASET_NAME="${DATASET_NAME:-/path/to/datasets/demo_video_dataset/videos}"
DATASET_META_NAME="${DATASET_META_NAME:-/path/to/datasets/demo_video_dataset/metadata.csv}"

export MODEL_DIR="${MODEL_DIR:-/path/to/models/Wan2.2-I2V-A14B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_DIR}/google/umt5-xxl/}"
export DIFFSYNTH_SKIP_DOWNLOAD=true
MODEL_PATHS_HIGH="$(python -c 'import json,os; root=os.environ["MODEL_DIR"]; print(json.dumps([[os.path.join(root, "high_noise_model", f"diffusion_pytorch_model-{i:05d}-of-00006.safetensors") for i in range(1, 7)], os.path.join(root, "models_t5_umt5-xxl-enc-bf16.pth"), os.path.join(root, "Wan2.1_VAE.pth")]))')"
MODEL_PATHS_LOW="$(python -c 'import json,os; root=os.environ["MODEL_DIR"]; print(json.dumps([[os.path.join(root, "low_noise_model", f"diffusion_pytorch_model-{i:05d}-of-00006.safetensors") for i in range(1, 7)], os.path.join(root, "models_t5_umt5-xxl-enc-bf16.pth"), os.path.join(root, "Wan2.1_VAE.pth")]))')"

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
  --num_frames 49 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 4 \
  --model_paths "$MODEL_PATHS_HIGH" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.2-I2V-A14B-full" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --extra_inputs "input_image" \
  --use_gradient_checkpointing_offload \
  --max_timestep_boundary 1 \
  --min_timestep_boundary 0.358 \
  --dataset_num_workers 4 \
  "$@"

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
  --num_frames 49 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 4 \
  --model_paths "$MODEL_PATHS_LOW" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.2-I2V-A14B-full" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --extra_inputs "input_image" \
  --use_gradient_checkpointing_offload \
  --max_timestep_boundary 0.358 \
  --min_timestep_boundary 0 \ \
  --dataset_num_workers 4 \
  "$@"
