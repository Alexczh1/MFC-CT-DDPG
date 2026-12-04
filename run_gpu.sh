#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
config=${1:-configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml}
shift "$(( $# > 0 ? 1 : 0 ))"
python train.py --config "$config" --device cuda "$@"
