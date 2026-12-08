#!/usr/bin/env bash
set -euo pipefail
# Run from src/SongFormer so the relative checkpoint/config paths resolve.
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD:$PWD/../third_party${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec python infer/infer.py "$@"
