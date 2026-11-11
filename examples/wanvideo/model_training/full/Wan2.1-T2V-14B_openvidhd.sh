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
DATASET_NAME="${DATASET_NAME:-/path/to/datasets/OpenVidHD/videos}"
DATASET_META_NAME="${DATASET_META_NAME:-/path/to/datasets/OpenVidHD/metadata.csv}"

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
DATETIME="${DATETIME:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_PATH="${SCRIPT_DIR}/outputs/Wan2.1-T2V-14B_openvidhd/${DATETIME}"
LOG_PATH="${SCRIPT_DIR}/logs/Wan2.1-T2V-14B_openvidhd/${DATETIME}.log"
PROFILER_DIR="${SCRIPT_DIR}/profiler_result/Wan2.1-T2V-14B_openvidhd/${DATETIME}"

echo "Training Wan2.1-T2V-14B_openvidhd information:"
echo -e "\033[32m  - Base path: $DATASET_NAME\033[0m"
echo -e "\033[32m  - Metadata: $DATASET_META_NAME\033[0m"
echo -e "\033[32m  - Model: $MODEL_PATHS\033[0m"
echo -e "\033[32m  - Profiler trace path: $PROFILER_DIR\033[0m"
echo -e "\033[32m  - Output path: $OUTPUT_PATH\033[0m"
echo -e "\033[32m  - Log path: $LOG_PATH\033[0m"


source "${PROJECT_ROOT}/.venv/bin/activate"

# torchrun supports NUMA binding, but Accelerate does not expose the option yet.
# Use the repository wrapper to forward it and load torch_musa's NUMA patch in
# the launcher process. Set DISABLE_NUMA_BIND=1 for an unbound A/B run.
NUMA_BIND_ARGS=(--numa_bind=node)
if [[ "${DISABLE_NUMA_BIND:-0}" == "1" ]]; then
  NUMA_BIND_ARGS=()
fi

# 多机训练参数（单机时 NNODES 默认为 1, NODE_RANK 默认为 0）
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export TORCH_MUSA_FSDP2_COMM_TYPE=1
# FSDP2 gradient reduce-scatter dtype: bf16, fp16, or fp32; computation stays BF16.
export DIFFSYNTH_FSDP_REDUCE_DTYPE=${DIFFSYNTH_FSDP_REDUCE_DTYPE:-fp32}
export PROFILER_SAVE_DIR=$PROFILER_DIR
#export FSDP_EXPLICIT_PREFETCH_LAYER_NUM=${FSDP_EXPLICIT_PREFETCH_LAYER_NUM:-0}
export FSDP_KEEP_LAST_N_BLOCKS_UNSHARDED=${FSDP_KEEP_LAST_N_BLOCKS_UNSHARDED:-2}

mkdir -p "$(dirname "$LOG_PATH")"

nohup python "${SCRIPT_DIR}/../accelerate_numa_launch.py" \
  "${NUMA_BIND_ARGS[@]}" \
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
  --model_paths "$MODEL_PATHS" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_PATH" \
  --trainable_models "dit" \
  --save_steps 100000 \
  --initialize_model_on_cpu \
  --max_train_steps 1000 \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --dataset_num_workers 4 \
  "$@" > "$LOG_PATH" 2>&1 &

#  --enable_profiling \
# --skip_pretrained_weights \
# --enable_hybrid_checkpoint \

TRAIN_PID=$!
echo -e "\033[33m Training started in background (PID: ${TRAIN_PID})\033[0m"
