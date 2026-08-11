#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
TRAIN_SCRIPT="${PROJECT_ROOT}/examples/minimax_h3/model_training/train.py"
ACCELERATE_CONFIG_PATH="${PROJECT_ROOT}/examples/minimax_h3/model_training/config/accelerate_config_fsdp2.yaml"

NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
MODEL_ROOT="${MODEL_ROOT:-/path/to/models/MiniMax-H3/FL2VA}"
DATASET_ROOT="${DATASET_ROOT:-/path/to/datasets/diffsynth_example_dataset/minimax_h3/MiniMax-H3-FL2VA}"
CACHE_DIR="${CACHE_DIR:-${PROJECT_ROOT}/models/train/MiniMax-H3-FL2VA-full-split-cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/models/train/MiniMax-H3-FL2VA-lora-fsdp2}"
DATASET_REPEAT="${DATASET_REPEAT:-10000}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-5}"
SAVE_STEPS="${SAVE_STEPS:-${MAX_TRAIN_STEPS}}"
SEED="${SEED:-42}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
LORA_RANK="${LORA_RANK:-32}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-qkv_proj,out_proj}"
STAGE="${STAGE:-train}"

# Reuse the validated H3 Full/FSDP2 runtime path.  FSDP2 remains responsible
# for sharding the frozen 33B base model; the optimizer sees LoRA parameters
# only.  The official DiffSynth H3 LoRA targets and learning rate are retained.
MINIMAX_H3_DETERMINISTIC_ADALN="${MINIMAX_H3_DETERMINISTIC_ADALN:-1}"
MINIMAX_H3_HYBRID_FLASH="${MINIMAX_H3_HYBRID_FLASH:-1}"
MINIMAX_H3_HYBRID_FLASH_LAYERS="${MINIMAX_H3_HYBRID_FLASH_LAYERS:-20}"
export MINIMAX_H3_DETERMINISTIC_ADALN
export MINIMAX_H3_HYBRID_FLASH MINIMAX_H3_HYBRID_FLASH_LAYERS
export TORCH_MUSA_FSDP2_COMM_TYPE="${TORCH_MUSA_FSDP2_COMM_TYPE:-0}"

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

require_file "${DATASET_ROOT}/metadata.csv"
require_file "${DATASET_ROOT}/video.mp4"
require_file "${MODEL_ROOT}/audio_vae/model.safetensors"
require_file "${MODEL_ROOT}/video_vae/source/model.safetensors"
require_file "${MODEL_ROOT}/processor/tokenizer.json"
require_glob_count "${MODEL_ROOT}/text_encoder/model-*-of-*.safetensors" 14
require_glob_count "${MODEL_ROOT}/transformer/model-*-of-*.safetensors" 13

echo "[MiniMax-H3][LoRA] mode=fsdp2 stage=${STAGE} backend=${ACCELERATOR_BACKEND} gpus=${NUM_GPUS_PER_NODE}"
echo "[MiniMax-H3][LoRA] model=${MODEL_ROOT}"
echo "[MiniMax-H3][LoRA] data=${DATASET_ROOT} repeat=${DATASET_REPEAT}"
echo "[MiniMax-H3][LoRA] cache=${CACHE_DIR} output=${OUTPUT_DIR}"
echo "[MiniMax-H3][LoRA] max_steps=${MAX_TRAIN_STEPS} save_steps=${SAVE_STEPS} seed=${SEED}"
echo "[MiniMax-H3][LoRA] rank=${LORA_RANK} targets=${LORA_TARGET_MODULES} learning_rate=${LEARNING_RATE}"
echo "[MiniMax-H3][LoRA] deterministic_adaln=${MINIMAX_H3_DETERMINISTIC_ADALN}"
echo "[MiniMax-H3][LoRA] hybrid_flash=${MINIMAX_H3_HYBRID_FLASH} hybrid_flash_layers=${MINIMAX_H3_HYBRID_FLASH_LAYERS}"
echo "[MiniMax-H3][LoRA] accelerate_config=${ACCELERATE_CONFIG_PATH}"

if [ "${STAGE}" = all ] || [ "${STAGE}" = data ]; then
    mkdir -p "${CACHE_DIR}"
    python -m torch.distributed.run \
        --nproc_per_node "${NUM_GPUS_PER_NODE}" \
        --master_port "${MASTER_PORT:-29500}" \
        "${TRAIN_SCRIPT}" \
        --dataset_base_path "${DATASET_ROOT}" \
        --dataset_metadata_path "${DATASET_ROOT}/metadata.csv" \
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
        --learning_rate "${LEARNING_RATE}" \
        --num_epochs 1 \
        --remove_prefix_in_ckpt "pipe.dit." \
        --output_path "${CACHE_DIR}" \
        --lora_base_model dit \
        --lora_target_modules "${LORA_TARGET_MODULES}" \
        --lora_rank "${LORA_RANK}" \
        --use_gradient_checkpointing \
        --initialize_model_on_cpu \
        --task "sft:data_process"
fi

if [ "${STAGE}" = all ] || [ "${STAGE}" = train ]; then
    if ! find "${CACHE_DIR}" -type f -name '*.pth' -print -quit | grep -q .; then
        echo "No preprocessing cache found under ${CACHE_DIR}. Run STAGE=data first." >&2
        exit 2
    fi
    mkdir -p "${OUTPUT_DIR}"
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
        --learning_rate "${LEARNING_RATE}" \
        --num_epochs 1 \
        --remove_prefix_in_ckpt "pipe.dit." \
        --output_path "${OUTPUT_DIR}" \
        --lora_base_model dit \
        --lora_target_modules "${LORA_TARGET_MODULES}" \
        --lora_rank "${LORA_RANK}" \
        --use_gradient_checkpointing \
        --find_unused_parameters \
        --initialize_model_on_cpu \
        --max_train_steps "${MAX_TRAIN_STEPS}" \
        --save_steps "${SAVE_STEPS}" \
        --seed "${SEED}" \
        --task "sft:train" \
        "$@"
fi
