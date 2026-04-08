#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

FAST_MODE="${FAST_MODE:-1}" \
MAX_SAMPLES="${MAX_SAMPLES:-4096}" \
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-4096}" \
TRAIN_CUTOFF_LEN="${TRAIN_CUTOFF_LEN:-2048}" \
POSTERIOR_SAMPLE_MAX_TOKENS="${POSTERIOR_SAMPLE_MAX_TOKENS:-2048}" \
POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-vllm}" \
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Initial-Reasoning-0.6B-4096-2048}" \
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Posterior-0.6B-4096-2048}" \
FINAL_MODEL_PATH="${FINAL_MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Reasoning-0.6B-GML-4096-2048}" \
FINAL_MIX_PATH="${FINAL_MIX_PATH:-${ROOT_DIR}/datasets/Variational-Posterior-0.6B-GML-mix-4096-2048}" \
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${ROOT_DIR}/artifacts/variational_reasoning_4096_2048}" \
bash "${SCRIPT_DIR}/run-local-0.6b-gml-pipeline.sh" "$@"
