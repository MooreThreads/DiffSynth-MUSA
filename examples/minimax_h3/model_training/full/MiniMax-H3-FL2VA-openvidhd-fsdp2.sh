#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
TRAIN_SCRIPT="${PROJECT_ROOT}/examples/minimax_h3/model_training/train.py"
ACCELERATE_CONFIG_PATH="${PROJECT_ROOT}/examples/minimax_h3/model_training/config/accelerate_config_fsdp2.yaml"

NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
MODEL_ROOT="${MODEL_ROOT:-/path/to/models/MiniMax-H3/FL2VA}"
DATASET_ROOT="${DATASET_ROOT:-/path/to/datasets/OpenVidHD}"
DATASET_METADATA="${DATASET_METADATA:-${DATASET_ROOT}/metadata_va_500.csv}"
CACHE_DIR="${CACHE_DIR:-${PROJECT_ROOT}/models/train/MiniMax-H3-FL2VA-openvidhd-split-cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/models/train/MiniMax-H3-FL2VA-openvidhd-fsdp2}"
DATASET_REPEAT="${DATASET_REPEAT:-10000}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-10000}"
SEED="${SEED:-42}"
MINIMAX_H3_DETERMINISTIC_ADALN="${MINIMAX_H3_DETERMINISTIC_ADALN:-0}"
export MINIMAX_H3_DETERMINISTIC_ADALN
# Hybrid FlashAttention checkpoint is enabled by default for the validated
# 20-layer configuration. Override with MINIMAX_H3_HYBRID_FLASH=0 or choose a
# different layer count with MINIMAX_H3_HYBRID_FLASH_LAYERS=N.
MINIMAX_H3_HYBRID_FLASH="${MINIMAX_H3_HYBRID_FLASH:-1}"
MINIMAX_H3_HYBRID_FLASH_LAYERS="${MINIMAX_H3_HYBRID_FLASH_LAYERS:-20}"
export MINIMAX_H3_HYBRID_FLASH MINIMAX_H3_HYBRID_FLASH_LAYERS
# The requested FSDP2 validation consumes the existing preprocessing cache.
STAGE="${STAGE:-train}"

source "${PROJECT_ROOT}/examples/minimax_h3/model_training/setup_env.sh" "${NUM_GPUS_PER_NODE}"
source "${PROJECT_ROOT}/.venv/bin/activate"

require_file() {
    if [ ! -f "$1" ]; then
        echo "Required file not found: $1" >&2
        exit 2
    fi
}

require_glob_count() {
    local pattern="$1"
    local expected="$2"
    local files=()
    shopt -s nullglob
    files=( ${pattern} )
    shopt -u nullglob
    if [ "${#files[@]}" -ne "${expected}" ]; then
        echo "Expected ${expected} files for ${pattern}, found ${#files[@]}." >&2
        exit 2
    fi
}

require_file "${DATASET_METADATA}"
require_file "${MODEL_ROOT}/audio_vae/model.safetensors"
require_file "${MODEL_ROOT}/video_vae/source/model.safetensors"
require_file "${MODEL_ROOT}/processor/tokenizer.json"
require_glob_count "${MODEL_ROOT}/text_encoder/model-*-of-*.safetensors" 14
require_glob_count "${MODEL_ROOT}/transformer/model-*-of-*.safetensors" 13

echo "[MiniMax-H3] mode=fsdp2 stage=${STAGE} backend=${ACCELERATOR_BACKEND} gpus=${NUM_GPUS_PER_NODE}"
echo "[MiniMax-H3] model=${MODEL_ROOT}"
echo "[MiniMax-H3] data=${DATASET_ROOT} metadata=${DATASET_METADATA} repeat=${DATASET_REPEAT}"
echo "[MiniMax-H3] cache=${CACHE_DIR} output=${OUTPUT_DIR} max_steps=${MAX_TRAIN_STEPS} seed=${SEED}"
echo "[MiniMax-H3] deterministic_adaln=${MINIMAX_H3_DETERMINISTIC_ADALN}"
echo "[MiniMax-H3] hybrid_flash=${MINIMAX_H3_HYBRID_FLASH} hybrid_flash_layers=${MINIMAX_H3_HYBRID_FLASH_LAYERS}"
echo "[MiniMax-H3] accelerate_config=${ACCELERATE_CONFIG_PATH}"

if [ "${STAGE}" = all ] || [ "${STAGE}" = data ]; then
    mkdir -p "${CACHE_DIR}"
    MINIMAX_H3_HYBRID_FLASH=0 python -m torch.distributed.run \
        --nproc_per_node "${NUM_GPUS_PER_NODE}" \
        --master_port "${MASTER_PORT:-29500}" \
        "${TRAIN_SCRIPT}" \
        --dataset_base_path "${DATASET_ROOT}" \
        --dataset_metadata_path "${DATASET_METADATA}" \
        --data_file_keys "video,input_audio" \
        --extra_inputs "input_audio,input_image,end_image" \
        --height 480 \
        --width 832 \
        --num_frames 124 \
        --dataset_repeat 1 \
        --dataset_num_workers 0 \
        --seed "${SEED}" \
        --model_id_with_origin_paths "${MODEL_ROOT}:text_encoder/model*.safetensors,${MODEL_ROOT}:video_vae/source/model.safetensors,${MODEL_ROOT}:audio_vae/model.safetensors" \
        --processor_path "${MODEL_ROOT}/processor" \
        --learning_rate 1e-5 \
        --num_epochs 1 \
        --remove_prefix_in_ckpt "pipe.dit." \
        --output_path "${CACHE_DIR}" \
        --trainable_models dit \
        --use_gradient_checkpointing \
        --silent_on_missing_audio \
        --initialize_model_on_cpu \
        --task "sft:data_process"
fi

if [ "${STAGE}" = all ] || [ "${STAGE}" = train ]; then
    if ! find "${CACHE_DIR}" -type f -name '*.pth' -print -quit | grep -q .; then
        echo "No preprocessing cache found under ${CACHE_DIR}. Run STAGE=data first." >&2
        exit 2
    fi
    mkdir -p "${OUTPUT_DIR}"
    # Accelerate 1.12 fully_shard's the BF16 checkpoint before its post-shard
    # FP32 optimizer-parameter upcast. CPU/meta avoids a full copy in MUSA VRAM.
    python -m accelerate.commands.accelerate_cli launch \
        --config_file "${ACCELERATE_CONFIG_PATH}" \
        --num_processes "${NUM_GPUS_PER_NODE}" \
        --num_machines 1 \
        --machine_rank 0 \
        --main_process_ip "${MASTER_ADDR:-127.0.0.1}" \
        --main_process_port "${MASTER_PORT:-29500}" \
        --mixed_precision bf16 \
        "${TRAIN_SCRIPT}" \
        --dataset_base_path "${CACHE_DIR}" \
        --data_file_keys "video,input_audio" \
        --extra_inputs "input_audio,input_image,end_image" \
        --height 480 \
        --width 832 \
        --num_frames 124 \
        --dataset_repeat "${DATASET_REPEAT}" \
        --dataset_num_workers 0 \
        --model_id_with_origin_paths "${MODEL_ROOT}:transformer/model*.safetensors" \
        --processor_path "${MODEL_ROOT}/processor" \
        --learning_rate 1e-5 \
        --num_epochs 1 \
        --remove_prefix_in_ckpt "pipe.dit." \
        --output_path "${OUTPUT_DIR}" \
        --trainable_models dit \
        --use_gradient_checkpointing \
        --find_unused_parameters \
        --initialize_model_on_cpu \
        --max_train_steps "${MAX_TRAIN_STEPS}" \
        --seed "${SEED}" \
        --task "sft:train" \
        "$@"
fi
