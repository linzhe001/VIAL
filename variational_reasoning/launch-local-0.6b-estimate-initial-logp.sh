#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEEPSPEED_BIN="${LLAMA_FACTORY_DEEPSPEED:-/root/miniconda3/envs/llama_factory/bin/deepspeed}"
SCRIPT_PATH="${ROOT_DIR}/variational_reasoning/estimate_logp_initial_reasoning_model.py"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-/root/autodl-fs/output}"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${ROOT_DIR}/models/Qwen3-VL-2B-Thinking}"
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${ROOT_DIR}/models/Qwen3-VL-2B-Thinking}"
SPLITS="${SPLITS:-0 1 2 3}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning}"
MASTER_PORT="${MASTER_PORT:-29500}"
NUM_GPUS="${NUM_GPUS:-1}"

for split_idx in ${SPLITS}; do
  posterior_dataset_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${split_idx}"
  out_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${split_idx}-initial_logps"
  echo "[run] split_idx=${split_idx} $(date -Is)"
  "${DEEPSPEED_BIN}" \
    --num_gpus "${NUM_GPUS}" \
    --master_port "${MASTER_PORT}" \
    "${SCRIPT_PATH}" \
    --split_idx "${split_idx}" \
    --posterior_name "${POSTERIOR_MODEL_PATH}" \
    --initial_reasoning_model "${INITIAL_MODEL_PATH}" \
    --posterior_dataset_path "${posterior_dataset_dir}" \
    --output_dir "${out_dir}" \
    "$@"
  echo "[done] split_idx=${split_idx} $(date -Is)"
done
