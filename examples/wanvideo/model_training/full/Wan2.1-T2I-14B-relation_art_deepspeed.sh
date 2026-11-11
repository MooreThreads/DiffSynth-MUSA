#!/bin/bash

# ============================================================
# GPU Environment (auto-detect MUSA/CUDA) + DeepSpeed ZeRO-2
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${SCRIPT_DIR}/../setup_env.sh" "${NUM_GPUS_PER_NODE}" deepspeed

# DeepSpeed ZeRO-2 (setup_env.sh deepspeed mode defaults to zero2; keep explicit)
export ACCELERATE_CONFIG="${SCRIPT_DIR}/../config/accelerate_config_zero2.yaml"

# ============================================================
# Dataset Configuration
# ============================================================
export AUTO_FUSED_OPS_LEVEL=0

DATASET_PATH="${DATASET_PATH:-/path/to/datasets}"
DATASET_NAME="${DATASET_PATH}/relaion-art-train"
DATASET_META_NAME="${DATASET_PATH}/relation_art_diffsynth_filtered.json"

MODEL_PATH="${MODEL_PATH:-/path/to/models/Wan2.1-T2V-14B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}/google/umt5-xxl/}"
MODEL_PATHS="[\
[\"${MODEL_PATH}/diffusion_pytorch_model-00001-of-00006.safetensors\",\
\"${MODEL_PATH}/diffusion_pytorch_model-00002-of-00006.safetensors\",\
\"${MODEL_PATH}/diffusion_pytorch_model-00003-of-00006.safetensors\",\
\"${MODEL_PATH}/diffusion_pytorch_model-00004-of-00006.safetensors\",\
\"${MODEL_PATH}/diffusion_pytorch_model-00005-of-00006.safetensors\",\
\"${MODEL_PATH}/diffusion_pytorch_model-00006-of-00006.safetensors\"],\
\"${MODEL_PATH}/models_t5_umt5-xxl-enc-bf16.pth\",\
\"${MODEL_PATH}/Wan2.1_VAE.pth\"]"
export DIFFSYNTH_SKIP_DOWNLOAD=true

echo "=============================================="
echo "Dataset Configuration"
echo "=============================================="
echo "  - Base path: $DATASET_NAME"
echo "  - Metadata: $DATASET_META_NAME"
echo "  - Model: $MODEL_PATHS"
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
  "${PROJECT_ROOT}/examples/wanvideo/model_training/train.py" \
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 256 \
  --width 512 \
  --num_frames 1 \
  --dataset_repeat 1 \
  --gradient_accumulation_steps 1 \
  --reshard_grad_accumulation \
  --model_paths "$MODEL_PATHS" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --learning_rate 1e-5 \
  --num_epochs 30 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2I-14B-relation_art-full-deepspeed-zero2" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --max_train_steps 1000 \
  --recompute_num_layers 4 \
  --dataset_num_workers 8 \
  "$@"
