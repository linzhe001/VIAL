#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export DISABLE_VERSION_CHECK="${DISABLE_VERSION_CHECK:-1}"

# User-editable environment executables
LLAMA_FACTORY_PYTHON="${LLAMA_FACTORY_PYTHON:-/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python}"
LLAMA_FACTORY_TORCHRUN="${LLAMA_FACTORY_TORCHRUN:-/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun}"
LLAMA_FACTORY_DEEPSPEED="${LLAMA_FACTORY_DEEPSPEED:-/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed}"
SKYTHOUGHT_PYTHON="${SKYTHOUGHT_PYTHON:-/autodl-fs/data/envs/verl/bin/python}"

# User-editable source data / model / output paths
RAW_BREAKHIS_ROOT="${RAW_BREAKHIS_ROOT:-/autodl-fs/data/BreakHis_data}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${ROOT_DIR}/models/Qwen3-VL-2B-Thinking}"
TASK_CONFIG_PATH="${TASK_CONFIG_PATH:-${ROOT_DIR}/variational_reasoning/breakhis_task_config.yaml}"

AUTODL_DATA_ROOT="${AUTODL_DATA_ROOT:-/autodl-fs/data}"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-${AUTODL_DATA_ROOT}/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"

SMOKE_DATASET_PATH="${SMOKE_DATASET_PATH:-${AUTODL_DATA_ROOT}/datasets/breakhis_variational_posterior_smoke_1}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning_smoke}"
FINAL_MIX_PATH="${FINAL_MIX_PATH:-${AUTODL_DATA_ROOT}/datasets/_smoke_variational_posterior_0.6b-GML-mix}"

# User-editable runtime behavior
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${BASE_MODEL_PATH}}"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${BASE_MODEL_PATH}}"
POSTERIOR_SAMPLE_ENFORCE_EAGER="${POSTERIOR_SAMPLE_ENFORCE_EAGER:-0}"
POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-vllm}"
SEEDS="${SEEDS:-0}"
SPLIT_IDS="${SPLIT_IDS:-0}"

CREATE_DATASET_SCRIPT="${ROOT_DIR}/variational_reasoning/create_breakhis_smoke_dataset.py"
PIPELINE_SCRIPT="${ROOT_DIR}/variational_reasoning/run-local-0.6b-gml-smoke.sh"

require_executable() {
  local path="$1"
  if [[ ! -x "${path}" ]]; then
    echo "Missing executable: ${path}" >&2
    exit 1
  fi
}

require_path() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

require_executable "${LLAMA_FACTORY_PYTHON}"
require_executable "${LLAMA_FACTORY_TORCHRUN}"
require_executable "${LLAMA_FACTORY_DEEPSPEED}"
require_executable "${SKYTHOUGHT_PYTHON}"
require_path "${RAW_BREAKHIS_ROOT}" "raw BreakHis root"
require_path "${BASE_MODEL_PATH}" "base model path"
require_path "${TASK_CONFIG_PATH}" "task config"

mkdir -p \
  "${AUTODL_DATA_ROOT}/datasets" \
  "${AUTODL_OUTPUT_ROOT}" \
  "${RUNTIME_CACHE_ROOT}" \
  "${ARTIFACT_ROOT}"

echo "[1/2] create 1-sample smoke dataset"
"${LLAMA_FACTORY_PYTHON}" "${CREATE_DATASET_SCRIPT}" \
  --raw_root "${RAW_BREAKHIS_ROOT}" \
  --output_dir "${SMOKE_DATASET_PATH}" \
  --max_samples 1

echo "[2/2] run smoke pipeline"
LLAMA_FACTORY_PYTHON="${LLAMA_FACTORY_PYTHON}" \
LLAMA_FACTORY_TORCHRUN="${LLAMA_FACTORY_TORCHRUN}" \
LLAMA_FACTORY_DEEPSPEED="${LLAMA_FACTORY_DEEPSPEED}" \
SKYTHOUGHT_PYTHON="${SKYTHOUGHT_PYTHON}" \
AUTODL_DATA_ROOT="${AUTODL_DATA_ROOT}" \
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT}" \
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT}" \
POSTERIOR_TRAIN_DATASET_PATH="${SMOKE_DATASET_PATH}" \
INITIAL_TRAIN_DATASET_PATH="${SMOKE_DATASET_PATH}" \
POSTERIOR_SAMPLE_DATASET_PATH="${SMOKE_DATASET_PATH}" \
BESPOKE_REFORMATTED_PATH="${SMOKE_DATASET_PATH}" \
ARTIFACT_ROOT="${ARTIFACT_ROOT}" \
FINAL_MIX_PATH="${FINAL_MIX_PATH}" \
BASE_MODEL_PATH="${BASE_MODEL_PATH}" \
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH}" \
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH}" \
POSTERIOR_SAMPLE_ENFORCE_EAGER="${POSTERIOR_SAMPLE_ENFORCE_EAGER}" \
POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND}" \
SEEDS="${SEEDS}" \
SPLIT_IDS="${SPLIT_IDS}" \
TASK_CONFIG="${TASK_CONFIG:-${TASK_CONFIG_PATH}}" \
bash "${PIPELINE_SCRIPT}" "$@"

echo
echo "Smoke test finished."
echo "smoke_dataset=${SMOKE_DATASET_PATH}"
echo "artifacts_root=${ARTIFACT_ROOT}"
echo "final_mix=${FINAL_MIX_PATH}"
