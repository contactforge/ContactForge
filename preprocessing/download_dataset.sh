#!/usr/bin/env bash
set -euo pipefail

hf download Leiyao-Cui/DexHOI --repo-type dataset \
  --revision "${2:-ed3b8d9fcd6c7d2dcaa98e94fabf5bdcdd0c403b}" \
  --local-dir "${1:-data/raw/DexHOI}" \
  --include 'subject_*/*/hand_reconstruction/right_hand.npz' \
  --include 'subject_*/*/object_pose/*.npz' \
  --include 'subject_*/*/object_pose/*.glb' \
  --include 'subject_*/multi_camera/*/calibration.json' \
  --include 'model/*' --include 'mhr_hand.py' \
  --include 'README.md' --include 'LICENSE' --include 'THIRD_PARTY_NOTICES.md'
