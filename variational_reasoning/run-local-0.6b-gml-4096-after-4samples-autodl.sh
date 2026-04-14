#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
AUTODL_ENV_FILE="${AUTODL_ENV_FILE:-${SCRIPT_DIR}/.autodl.env}"
AUTODL_DATA_ROOT="${AUTODL_DATA_ROOT:-/root/autodl-fs}"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-${AUTODL_DATA_ROOT}/output}"
LOCAL_SHUTDOWN_ENABLED="${LOCAL_SHUTDOWN_ENABLED:-1}"

if [[ -f "${AUTODL_ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${AUTODL_ENV_FILE}"
  set +a
fi

CONTINUE_SEEDS="${CONTINUE_SEEDS:-0 1 2 3}"
CONTINUE_SPLIT_IDS="${CONTINUE_SPLIT_IDS:-${CONTINUE_SEEDS}}"
EXPECTED_CONTINUE_SPLITS="${EXPECTED_CONTINUE_SPLITS:-4}"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B-4096}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning_4096}"

count_words() {
  local count=0
  local item
  for item in $1; do
    count=$((count + 1))
  done
  printf '%s\n' "${count}"
}

is_complete_dataset_dir() {
  local path="$1"
  [[ -f "${path}/dataset_dict.json" && -f "${path}/train/state.json" ]]
}

has_model_dir() {
  local path="$1"
  [[ -f "${path}/model.safetensors" ]]
}

preflight_after_four_samples() {
  local split_count split_idx sample_dir missing=0

  split_count="$(count_words "${CONTINUE_SPLIT_IDS}")"
  if [[ "${split_count}" != "${EXPECTED_CONTINUE_SPLITS}" ]]; then
    echo "Expected ${EXPECTED_CONTINUE_SPLITS} split ids, got ${split_count}: ${CONTINUE_SPLIT_IDS}" >&2
    exit 1
  fi

  if ! has_model_dir "${INITIAL_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B-4096}"; then
    echo "Missing initial model: ${INITIAL_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B-4096}" >&2
    exit 1
  fi

  if ! has_model_dir "${POSTERIOR_MODEL_PATH}"; then
    echo "Missing posterior model: ${POSTERIOR_MODEL_PATH}" >&2
    exit 1
  fi

  for split_idx in ${CONTINUE_SPLIT_IDS}; do
    sample_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${split_idx}"
    if ! is_complete_dataset_dir "${sample_dir}"; then
      echo "Missing or incomplete posterior sample split ${split_idx}: ${sample_dir}" >&2
      missing=1
    fi
  done

  if [[ "${missing}" == "1" ]]; then
    echo "Stop here. This script intentionally does not run posterior sampling; finish the 4 sample splits first." >&2
    exit 1
  fi
}

if [[ "${STATUS_ONLY:-0}" != "1" ]]; then
  preflight_after_four_samples
fi

FAST_MODE="${FAST_MODE:-1}" \
MAX_SAMPLES="${MAX_SAMPLES:-4096}" \
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-4096}" \
TRAIN_CUTOFF_LEN="${TRAIN_CUTOFF_LEN:-4096}" \
SEEDS="${CONTINUE_SEEDS}" \
SPLIT_IDS="${CONTINUE_SPLIT_IDS}" \
EXPECTED_FULL_SPLITS="${EXPECTED_CONTINUE_SPLITS}" \
RUN_INITIAL_TRAIN="0" \
RUN_POSTERIOR_TRAIN="0" \
RUN_POSTERIOR_SAMPLE="0" \
RUN_INITIAL_LOGP="${RUN_INITIAL_LOGP:-1}" \
RUN_POSTERIOR_LOGP="${RUN_POSTERIOR_LOGP:-1}" \
RUN_BUILD_GML="${RUN_BUILD_GML:-1}" \
RUN_FINAL_TRAIN="${RUN_FINAL_TRAIN:-1}" \
LLAMA_FACTORY_PYTHON="${LLAMA_FACTORY_PYTHON:-/root/miniconda3/envs/llama_factory/bin/python}" \
LLAMA_FACTORY_TORCHRUN="${LLAMA_FACTORY_TORCHRUN:-/root/miniconda3/envs/llama_factory/bin/torchrun}" \
LLAMA_FACTORY_DEEPSPEED="${LLAMA_FACTORY_DEEPSPEED:-/root/miniconda3/envs/llama_factory/bin/deepspeed}" \
SKYTHOUGHT_PYTHON="${SKYTHOUGHT_PYTHON:-/root/miniconda3/envs/llama_factory/bin/python}" \
SINGLE_GPU_DEEPSPEED_GLOO="${SINGLE_GPU_DEEPSPEED_GLOO:-1}" \
TRAIN_REPORT_TO="${TRAIN_REPORT_TO:-wandb}" \
TRAIN_PLOT_LOSS="${TRAIN_PLOT_LOSS:-true}" \
AUTODL_NOTIFY_ENABLED="${AUTODL_NOTIFY_ENABLED:-1}" \
AUTODL_NOTIFY_ON_STAGE="${AUTODL_NOTIFY_ON_STAGE:-1}" \
AUTODL_NOTIFY_ON_EXIT="${AUTODL_NOTIFY_ON_EXIT:-1}" \
AUTODL_AUTO_POWEROFF="${AUTODL_AUTO_POWEROFF:-0}" \
INITIAL_TRAIN_DATASET_NAME="${INITIAL_TRAIN_DATASET_NAME:-Bespoke-Stratos-17k-Reasoning-4096}" \
INITIAL_TRAIN_DATASET_PATH="${INITIAL_TRAIN_DATASET_PATH:-${AUTODL_DATA_ROOT}/Bespoke-Stratos-17k-Reasoning-4096/data/train-00000-of-00001.parquet}" \
POSTERIOR_TRAIN_DATASET_NAME="${POSTERIOR_TRAIN_DATASET_NAME:-Bespoke-Stratos-17k-Train-Posterior-PB-4096}" \
POSTERIOR_TRAIN_DATASET_PATH="${POSTERIOR_TRAIN_DATASET_PATH:-${AUTODL_DATA_ROOT}/Bespoke-Stratos-17k-Train-Posterior-PB-4096/data/train-00000-of-00001.parquet}" \
BESPOKE_REFORMATTED_PATH="${BESPOKE_REFORMATTED_PATH:-${AUTODL_DATA_ROOT}/Bespoke-Stratos-17k-Reformatted-4096}" \
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B-4096}" \
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH}" \
FINAL_MODEL_PATH="${FINAL_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Variational-Reasoning-0.6B-GML-4096}" \
FINAL_MIX_PATH="${FINAL_MIX_PATH:-${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B-GML-mix-4096}" \
ARTIFACT_ROOT="${ARTIFACT_ROOT}" \
bash "${SCRIPT_DIR}/run-local-0.6b-gml-pipeline.sh" "$@"

if [[ "${STATUS_ONLY:-0}" != "1" && "${LOCAL_SHUTDOWN_ENABLED}" == "1" ]]; then
  shutdown -h now
fi
