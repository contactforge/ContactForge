#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then
    echo 'Usage: bash ik/run_ik.sh RAW_DIR HAND CANONICAL_DIR PROJECT_DIR' >&2
    exit 2
fi
IK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$IK_ROOT:$4/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
IK_PYTHON=${PEN_PYTHON:-python}
IK_ENV_PREFIX=$("$IK_PYTHON" -c 'import sys; print(sys.prefix)')
export LD_LIBRARY_PATH="$IK_ENV_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$IK_PYTHON" "$IK_ROOT/pipeline.py" "$@"
