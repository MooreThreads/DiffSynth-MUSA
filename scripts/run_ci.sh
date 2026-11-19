#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

: "${WORKSPACE:=${PROJECT_ROOT}}"
: "${CI_OUTPUT_DIR:=${WORKSPACE}/.ci_output}"
export CI_OUTPUT_DIR
: "${GUARD_TOL:=0.01}"
: "${ACCELERATOR_BACKEND:=musa}"
export GUARD_TOL ACCELERATOR_BACKEND

# The CI image has no /.venv: use the system python. Disable torch 2.13's
# backend autoload (torch_musa has no _autoload hook) before importing torch.
git config --global --add safe.directory "*"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
PYTHON="${PYTHON:-$(command -v python3)}"
export PYTHON
"$PYTHON" -c 'import torch; print(f"torch={torch.__version__}")'

if [[ -f /.venv/bin/activate ]]; then
    source /.venv/bin/activate
fi
bash "${SCRIPT_DIR}/run_lint.sh"
bash "${SCRIPT_DIR}/run_unit_tests.sh"
bash "${SCRIPT_DIR}/run_guard.sh"
