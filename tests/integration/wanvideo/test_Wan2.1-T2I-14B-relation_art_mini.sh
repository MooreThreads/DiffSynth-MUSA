#!/bin/bash
# ============================================================================
# CI guard mini-training for Wan2.1-T2I-14B (relation_art)
# ----------------------------------------------------------------------------
# This is the CI "prototype" of the full training script
# (../full/Wan2.1-T2I-14B-relation_art.sh). It runs the SAME training code
# (train.py) on the SAME full dataset, but is capped at --max_train_steps 100
# so the run finishes fast enough to gate every MR.
#
# Reduced footprint (2026-10-21): batch_size=1, gradient_accumulation_steps=1,
# height=256, width=256, max_train_steps=100. The golden it is compared against
# is a CUDA (r202 / H20) baseline generated with these SAME train.py args; the
# MUSA CI run is compared to it within GUARD_TOL (1%). Keep these args in
# lockstep with the golden CSV, or regenerate the golden whenever they change.
#
# Design notes (see tests/README.md):
#   * Runs in the FOREGROUND so the CI job's exit code reflects training.
#   * Uses the image-baked venv at /.venv (NOT a project-local venv).
#   * Writes loss.csv to $OUTPUT_PATH/logs/loss.csv (fixed path) so the
#     regression guard can find it deterministically.
#   * dataset/model paths point at the shared storage mounted into the CI
#     container (/path/to/internal_share/...); override them via "$@" if needed.
#   * Resolution/frames already satisfy CI constraints (h,w multiples of 16;
#     num_frames = 4*n+1).
#
# Any extra args passed to this script are forwarded to train.py (via "$@").
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
NUM_GPUS_PER_NODE=8
source "${PROJECT_ROOT}/examples/wanvideo/model_training/setup_env.sh" "${NUM_GPUS_PER_NODE}"

export AUTO_FUSED_OPS_LEVEL=0
: "${WORKSPACE:=${PROJECT_ROOT}}"
: "${CI_OUTPUT_DIR:=${WORKSPACE}/.ci_output}"
: "${GUARD_TOL:=0.01}"
: "${ACCELERATOR_BACKEND:=musa}"
export CI_OUTPUT_DIR GUARD_TOL ACCELERATOR_BACKEND

DATASET_PATH="${DATASET_PATH:-/path/to/datasets}"
DATASET_NAME="${DATASET_PATH}/relaion-art-train"
DATASET_META_NAME="${DATASET_PATH}/relation_art_diffsynth_filtered.json"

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

OUTPUT_PATH="${CI_OUTPUT_DIR:-/ci_output}/t2i_14b"
LOG_PATH="${OUTPUT_PATH}/train.log"

if [[ -f "${PROJECT_ROOT}/.venv/bin/activate" ]]; then
    source "${PROJECT_ROOT}/.venv/bin/activate"
elif [[ -f "/.venv/bin/activate" ]]; then
    source "/.venv/bin/activate"
fi

# multi-node (single node by default)
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export TORCH_MUSA_FSDP2_COMM_TYPE=1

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
  --width 256 \
  --num_frames 1 \
  --dataset_repeat 1 \
  --gradient_accumulation_steps 1 \
  --reshard_grad_accumulation \
  --model_paths "$MODEL_PATHS" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --learning_rate 1e-5 \
  --num_epochs 30 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_PATH" \
  --trainable_models "dit" \
  --save_steps 100000 \
  --max_train_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 4 \
  --dataset_num_workers 8 \
  "$@" 2>&1 | tee "$LOG_PATH"
train_rc=${PIPESTATUS[0]}
set -e
if [[ "${train_rc}" -ne 0 ]]; then
    echo "T2I training failed (rc=${train_rc}); last 60 train.log lines:" >&2
    tail -n 60 "$LOG_PATH" >&2 || true
    exit "${train_rc}"
fi

CURRENT_CSV="${OUTPUT_PATH}/logs/loss.csv"
GOLDEN_CSV="${PROJECT_ROOT}/tests/regression/wanvideo/golden/Wan2.1-T2I-14B-relation_art_loss_golden.csv"
if [[ ! -f "${CURRENT_CSV}" ]]; then
    echo "T2I loss CSV missing: ${CURRENT_CSV}" >&2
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

echo "T2I training and loss guard finished. loss.csv -> ${CURRENT_CSV}"
