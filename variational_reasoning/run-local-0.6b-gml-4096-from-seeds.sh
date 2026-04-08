#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FAST_MODE="${FAST_MODE:-1}" \
MAX_SAMPLES="${MAX_SAMPLES:-4096}" \
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-4096}" \
bash "${SCRIPT_DIR}/run-local-0.6b-gml-from-seeds.sh" "$@"
