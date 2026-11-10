#!/bin/bash
# ============================================================
# Auto-detect GPU backend (MUSA or CUDA) and set environment
# ============================================================
#
# Usage: source setup_env.sh [NUM_GPUS] [MODE]
#   NUM_GPUS defaults to 8
#   MODE     defaults to "fsdp2", can be "deepspeed"
#
# Exported variables:
#   ACCELERATOR_BACKEND  - "musa" or "cuda"
#   ACCELERATE_CONFIG    - path to the accelerate config file
#   GPU_VISIBLE_DEVICES  - device IDs string
#   NUM_GPUS             - number of GPUs
#
# Detection logic:
#   1. If ACCELERATOR_BACKEND is already set, respect it
#   2. Otherwise, detect via `musa-smi` command or /usr/local/musa directory

NUM_GPUS="${1:-8}"
MODE="${2:-fsdp2}"

# --- Detect backend ---
if [ -z "${ACCELERATOR_BACKEND:-}" ]; then
    if command -v musa-smi &>/dev/null || [ -d "/usr/local/musa" ]; then
        export ACCELERATOR_BACKEND="musa"
    else
        export ACCELERATOR_BACKEND="cuda"
    fi
fi

SETUP_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Select accelerate config by mode ---
case "$MODE" in
    deepspeed)
        export ACCELERATE_CONFIG="${SETUP_ENV_DIR}/config/accelerate_config_zero2.yaml"
        ;;
    fsdp2|*)
        export ACCELERATE_CONFIG="${SETUP_ENV_DIR}/config/accelerate_config_fsdp2.yaml"
        ;;
esac

if [ ! -f "${ACCELERATE_CONFIG}" ]; then
    echo "Configuration file not found: ${ACCELERATE_CONFIG}" >&2
    return 1 2>/dev/null || exit 1
fi


echo "env information:"
echo -e "\033[34m  - GPU Backend: $ACCELERATOR_BACKEND\033[0m"
echo -e "\033[34m  - Distributed Mode: $MODE\033[0m"

if [ "$ACCELERATOR_BACKEND" = "musa" ]; then
    # ============================================================
    # MUSA (Moore Threads) Environment
    # ============================================================
    export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH}

    # Best-effort: ensure torchada (cuda->musa adapter, PyPI) is available so the
    # shim in diffsynth_musa/__init__.py can activate. Non-fatal: if it
    # cannot be installed (e.g. no package index in CI), the import falls back to a
    # warning and training proceeds without the shim (the previous working state).
    if [ "${SKIP_TORCHADA_PROBE:-0}" != "1" ] && ! /.venv/bin/python -c "import torchada" 2>/dev/null; then
        uv pip install torchada --nodeps 2>/dev/null \
            || /.venv/bin/python -m pip install torchada --no-deps --quiet 2>/dev/null \
            || echo "WARN: torchada unavailable; cuda->musa shim disabled"
    fi
    export MUSA_VISIBLE_DEVICES="$(seq -s, 0 $((NUM_GPUS - 1)))"
    export MUSA_EXECUTION_TIMEOUT=3200000
    export MCCL_PROTOS=2
    export MCCL_ALGOS=1
    export MCCL_CHECK_POINTERS=0
    export MCCL_IB_GID_INDEX=3
    export MUSA_DEVICE_MAX_CONNECTIONS=1
    export MUSA_BLOCK_SCHEDULE_MODE=1
    export MCCL_BUFFSIZE=20971520
    export MCCL_NET_SHARED_BUFFERS=0

    export MUSA_USERQ=1
    export TORCH_MCCL_AVOID_RECORD_STREAMS=1
    export PYTORCH_MUSA_ALLOC_CONF="expandable_segments:True"

    export DIFFSYNTH_VAE_CHANNELS_LAST=${DIFFSYNTH_VAE_CHANNELS_LAST:-1}

    if [ "$MODE" = "fsdp2" ]; then
        export TORCH_MUSA_FSDP2_ENABLE_CE_COMM=1
        export TORCH_MUSA_FSDP2_OVERLAP_LEVEL=2
        export FSDP_EXPLICIT_PREFETCH_LAYER_NUM=2
        #export ENABLE_INTRA_NODE_COMM=1
        #export TORCH_CPP_LOG_LEVEL=INFO
    fi

    echo -e "\033[34m  - MUSA_VISIBLE_DEVICES=$MUSA_VISIBLE_DEVICES\033[0m"

else
    # ============================================================
    # CUDA (NVIDIA) Environment
    # ============================================================
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NUM_GPUS - 1)))"
    export NCCL_IB_GID_INDEX=3
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

    if [ "$MODE" = "fsdp2" ]; then
        export FSDP_EXPLICIT_PREFETCH_LAYER_NUM=2
    fi

    echo -e "\033[34m  - CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES\033[0m"

fi

echo -e "\033[34m  - NUM_GPUS=$NUM_GPUS\033[0m"
echo -e "\033[34m  - ACCELERATE_CONFIG=$ACCELERATE_CONFIG\033[0m"
