#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

"${PYTHON:-python3}" -m compileall -q diffsynth_musa examples

while IFS= read -r -d '' script; do
    bash -n "$script"
done < <(find examples tests scripts -name '*.sh' -print0)

while IFS= read -r -d '' script; do
    case "$(basename "$script")" in
        test_*.sh) ;;
        *)
            printf 'Integration shell test must start with test_: %s\n' "$script" >&2
            exit 1
            ;;
    esac
done < <(find tests/integration -type f -name '*.sh' -print0)

printf '%s\n' "Lint and syntax checks passed."
