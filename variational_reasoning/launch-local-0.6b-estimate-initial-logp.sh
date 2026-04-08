#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.miniforge3/envs/llama_factory/bin/python"
DEEPSPEED_BIN="${ROOT_DIR}/.miniforge3/envs/llama_factory/bin/deepspeed"
SCRIPT_PATH="${ROOT_DIR}/variational_reasoning/estimate_logp_initial_reasoning_model.py"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Posterior-0.6B}"
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Initial-Reasoning-0.6B}"
SPLITS="${SPLITS:-0 1 2 3 4 5 6 7}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${ROOT_DIR}/artifacts/variational_reasoning}"
MASTER_PORT="${MASTER_PORT:-29500}"

export XDG_CACHE_HOME="${ROOT_DIR}/.cache"
export HF_HOME="${ROOT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

is_complete_dataset_dir() {
  local path="$1"
  [[ -f "${path}/dataset_dict.json" && -f "${path}/train/state.json" ]]
}

NUM_GPUS="${NUM_GPUS:-$("${PYTHON_BIN}" - <<'PY'
import torch
count = torch.cuda.device_count()
print(count if count > 0 else 1)
PY
)}"

for split_idx in ${SPLITS}; do
  posterior_dataset_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${split_idx}"
  out_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${split_idx}-initial_logps"
  if is_complete_dataset_dir "${out_dir}"; then
    echo "[skip] split_idx=${split_idx} output exists: ${out_dir}"
    continue
  fi
  if [[ -e "${out_dir}" ]]; then
    echo "[error] incomplete output exists for split_idx=${split_idx}: ${out_dir}" >&2
    echo "Remove the directory and rerun the script." >&2
    exit 1
  fi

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
