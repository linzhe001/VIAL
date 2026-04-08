#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SMOKE_MODE="${SMOKE_MODE:-1}" \
MAX_SAMPLES="${MAX_SAMPLES:-1}" \
SEEDS="${SEEDS:-0}" \
SPLIT_IDS="${SPLIT_IDS:-${SEEDS:-0}}" \
RUN_INITIAL_TRAIN="${RUN_INITIAL_TRAIN:-0}" \
RUN_POSTERIOR_TRAIN="${RUN_POSTERIOR_TRAIN:-0}" \
RUN_POSTERIOR_SAMPLE="${RUN_POSTERIOR_SAMPLE:-1}" \
RUN_INITIAL_LOGP="${RUN_INITIAL_LOGP:-1}" \
RUN_POSTERIOR_LOGP="${RUN_POSTERIOR_LOGP:-1}" \
RUN_BUILD_GML="${RUN_BUILD_GML:-1}" \
RUN_FINAL_TRAIN="${RUN_FINAL_TRAIN:-0}" \
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${ROOT_DIR}/artifacts/variational_reasoning_smoke}" \
FINAL_MIX_PATH="${FINAL_MIX_PATH:-${ROOT_DIR}/datasets/_smoke_variational_posterior_0.6b-GML-mix}" \
POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-transformers}" \
bash "${SCRIPT_DIR}/run-local-0.6b-gml-pipeline.sh" "$@"
