#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

INTEGRATION_DIR="${PROJECT_ROOT}/tests/integration"
mapfile -d '' TEST_SCRIPTS < <(find "${INTEGRATION_DIR}" -type f -name 'test_*.sh' -print0 | sort -z)
if [[ ${#TEST_SCRIPTS[@]} -eq 0 ]]; then
    echo "No integration shell tests found under ${INTEGRATION_DIR}" >&2
    exit 2
fi

for test_script in "${TEST_SCRIPTS[@]}"; do
    echo "[integration] Running ${test_script#"${PROJECT_ROOT}/"}"
    bash "${test_script}"
done
