#!/usr/bin/env bash
# Run tests that must not require a GPU, model weights, or a dataset.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

"${PYTHON:-python3}" -m unittest discover -s tests/unit -p 'test_*.py' -v
