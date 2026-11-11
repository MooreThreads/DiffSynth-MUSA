#!/bin/bash
# ============================================================================
# CI guard mini-training for Wan2.1-T2V-14B (OpenVidHD)
# ----------------------------------------------------------------------------
# Runs the Wan2.1-T2V-14B DiT on the full OpenVidHD dataset for 100 optimizer
# steps. The CI run keeps the training configuration small enough for a guard,
# writes loss.csv, and does not save model checkpoints.
#
# Dimensions satisfy the CI constraints: 256x448 and 17 frames (= 4*4+1).
# The same script is used in the r20 MUSA and r202 CUDA containers.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${PROJECT_ROOT}/examples/wanvideo/model_training/setup_env.sh" "${NUM_GPUS_PER_NODE}"
: "${WORKSPACE:=${PROJECT_ROOT}}"
: "${CI_OUTPUT_DIR:=${WORKSPACE}/.ci_output}"
: "${GUARD_TOL:=0.01}"
: "${ACCELERATOR_BACKEND:=musa}"
export CI_OUTPUT_DIR GUARD_TOL ACCELERATOR_BACKEND

DATASET_NAME="${DATASET_NAME:-/path/to/datasets/OpenVidHD/videos}"
DATASET_META_NAME="${DATASET_META_NAME:-/path/to/datasets/OpenVidHD/metadata.csv}"
MODEL_PATH="${MODEL_PATH:-/path/to/models/Wan2.1-T2V-14B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}/google/umt5-xxl/}"
export DIFFSYNTH_SKIP_DOWNLOAD=true
MODEL_PATHS=$(cat <<EOF
[
  ["${MODEL_PATH}/diffusion_pytorch_model-00001-of-00006.safetensors", "${MODEL_PATH}/diffusion_pytorch_model-00002-of-00006.safetensors", "${MODEL_PATH}/diffusion_pytorch_model-00003-of-00006.safetensors", "${MODEL_PATH}/diffusion_pytorch_model-00004-of-00006.safetensors", "${MODEL_PATH}/diffusion_pytorch_model-00005-of-00006.safetensors", "${MODEL_PATH}/diffusion_pytorch_model-00006-of-00006.safetensors"],
  "${MODEL_PATH}/models_t5_umt5-xxl-enc-bf16.pth",
  "${MODEL_PATH}/Wan2.1_VAE.pth"
]
EOF
)

OUTPUT_PATH="${CI_OUTPUT_DIR:-/ci_output}/t2v_14b_wan21"
LOG_PATH="${OUTPUT_PATH}/train.log"

if [[ -f "${PROJECT_ROOT}/.venv/bin/activate" ]]; then
    source "${PROJECT_ROOT}/.venv/bin/activate"
elif [[ -f "/.venv/bin/activate" ]]; then
    source "/.venv/bin/activate"
fi

export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

mkdir -p "$(dirname "$LOG_PATH")"
rm -f "${OUTPUT_PATH}/logs/loss.csv" "${OUTPUT_PATH}/guard_report.json"

set +e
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
  --height 256 \
  --width 448 \
  --num_frames 17 \
  --dataset_repeat 1 \
  --gradient_accumulation_steps 1 \
  --model_paths "$MODEL_PATHS" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_PATH" \
  --trainable_models "dit" \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --dataset_num_workers 4 \
  --max_train_steps 100 \
  "$@" 2>&1 | tee "$LOG_PATH"
train_rc=${PIPESTATUS[0]}
set -e
if [[ "${train_rc}" -ne 0 ]]; then
    echo "T2V training failed (rc=${train_rc}); last 60 train.log lines:" >&2
    tail -n 60 "$LOG_PATH" >&2 || true
    exit "${train_rc}"
fi

CURRENT_CSV="${OUTPUT_PATH}/logs/loss.csv"
GOLDEN_CSV="${PROJECT_ROOT}/tests/regression/wanvideo/golden/Wan2.1-T2V-14B_openvidehd_loss_golden.csv"
if [[ ! -f "${CURRENT_CSV}" ]]; then
    echo "T2V loss CSV missing: ${CURRENT_CSV}" >&2
    find "${CI_OUTPUT_DIR}" -name loss.csv -print 2>/dev/null || true
    exit 3
fi
python "${PROJECT_ROOT}/tests/utils/compare_loss.py" \
    --current "${CURRENT_CSV}" \
    --golden "${GOLDEN_CSV}" \
    --steps 100 \
    --tol "${GUARD_TOL}" \
    --metric loss \
    --report "${OUTPUT_PATH}/guard_report.json"

echo "T2V training and loss guard finished. loss.csv -> ${CURRENT_CSV}"
