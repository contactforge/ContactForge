#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
config="$root/training/configs/pick_and_place.json"
gpu_args=()
# An optional first GPU number overrides training_gpu in the selected config.
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    gpu_args=(--gpu "$1")
    shift
fi
if [[ $# -gt 0 && "$1" != --* ]]; then
    if [[ -f "$1" ]]; then config="$1"; else config="$root/training/configs/$1.json"; fi
    shift
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=disable PYTORCH_ALLOC_CONF=expandable_segments:True
unset PEN_EARLY_STOP_FILE PEN_VAL_REGISTRY
python="${CONTACTFORGE_PYTHON:-${HAND_MIMIC_PYTHON:-python}}"
if [[ ! -x "$python" ]]; then python="$(command -v python)"; fi
exec "$python" -u "$root/training/train.py" --config "$config" "${gpu_args[@]}" "$@"
