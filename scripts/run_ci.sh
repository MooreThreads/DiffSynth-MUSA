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

# Keep container checks in the test workflow; Jenkins only owns the container.
git config --global --add safe.directory "*"
test -x /.venv/bin/python
/.venv/bin/python -c 'import torch, torch_musa; print(f"torch={torch.__version__}, torch_musa={torch_musa.__version__}")'
test -d /path/to/datasets
test -d /path/to/models

source /.venv/bin/activate
bash "${SCRIPT_DIR}/run_lint.sh"
bash "${SCRIPT_DIR}/run_unit_tests.sh"
bash "${SCRIPT_DIR}/run_guard.sh"
