#!/bin/bash

# Backend-neutral environment for MiniMax-H3. This file is intentionally
# independent from examples/wanvideo so the established Wan path is unchanged.

NUM_GPUS="${1:-8}"

if [ -z "${ACCELERATOR_BACKEND:-}" ]; then
    if command -v mthreads-gmi >/dev/null 2>&1 || [ -d /usr/local/musa ]; then
        export ACCELERATOR_BACKEND=musa
    else
        export ACCELERATOR_BACKEND=cuda
    fi
fi

if [ "${ACCELERATOR_BACKEND}" = musa ]; then
    export LD_LIBRARY_PATH="/usr/local/openmpi/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH:-}"
    if [ -z "${MUSA_VISIBLE_DEVICES:-}" ]; then
        export MUSA_VISIBLE_DEVICES
        MUSA_VISIBLE_DEVICES="$(seq -s, 0 "$((NUM_GPUS - 1))")"
    fi
    export MUSA_EXECUTION_TIMEOUT="${MUSA_EXECUTION_TIMEOUT:-3200000}"
    export MCCL_PROTOS="${MCCL_PROTOS:-2}"
    export MCCL_ALGOS="${MCCL_ALGOS:-1}"
    export MCCL_CHECK_POINTERS="${MCCL_CHECK_POINTERS:-0}"
    export MCCL_IB_GID_INDEX="${MCCL_IB_GID_INDEX:-3}"
    export MUSA_DEVICE_MAX_CONNECTIONS="${MUSA_DEVICE_MAX_CONNECTIONS:-1}"
    export MUSA_BLOCK_SCHEDULE_MODE="${MUSA_BLOCK_SCHEDULE_MODE:-1}"
    export MCCL_BUFFSIZE="${MCCL_BUFFSIZE:-20971520}"
    export MCCL_NET_SHARED_BUFFERS="${MCCL_NET_SHARED_BUFFERS:-0}"
    export MUSA_USERQ="${MUSA_USERQ:-1}"
    export TORCH_MCCL_AVOID_RECORD_STREAMS="${TORCH_MCCL_AVOID_RECORD_STREAMS:-1}"
    export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
    # export TORCH_MUSA_FSDP2_ENABLE_CE_COMM="${TORCH_MUSA_FSDP2_ENABLE_CE_COMM:-1}"
    # Level 2 keeps the next all-gather copy-in alive on a separate stream and
    # pushes the 33B DiT close to 80GB. Level 0 gives stable post-warmup memory
    # on this workload and remains overridable for controlled A/B tests.
    export TORCH_MUSA_FSDP2_OVERLAP_LEVEL="${TORCH_MUSA_FSDP2_OVERLAP_LEVEL:-0}"
    echo "[Environment] backend=musa devices=${MUSA_VISIBLE_DEVICES}"
elif [ "${ACCELERATOR_BACKEND}" = cuda ]; then
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
        export CUDA_VISIBLE_DEVICES
        CUDA_VISIBLE_DEVICES="$(seq -s, 0 "$((NUM_GPUS - 1))")"
    fi
    export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    echo "[Environment] backend=cuda devices=${CUDA_VISIBLE_DEVICES}"
else
    echo "Unsupported ACCELERATOR_BACKEND=${ACCELERATOR_BACKEND}; expected musa or cuda." >&2
    return 2 2>/dev/null || exit 2
fi
