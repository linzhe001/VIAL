#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${LLAMA_FACTORY_PYTHON:-/root/miniconda3/envs/llama_factory/bin/python}"
DEEPSPEED_BIN="${LLAMA_FACTORY_DEEPSPEED:-/root/miniconda3/envs/llama_factory/bin/deepspeed}"
SCRIPT_PATH="${ROOT_DIR}/variational_reasoning/estimate_logp_initial_reasoning_model.py"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-/root/autodl-fs/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B}"
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B}"
SPLITS="${SPLITS:-0 1 2 3}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning}"
MASTER_PORT="${MASTER_PORT:-29500}"
SINGLE_GPU_DEEPSPEED_GLOO="${SINGLE_GPU_DEEPSPEED_GLOO:-0}"
if [[ "${SINGLE_GPU_DEEPSPEED_GLOO}" == "1" ]]; then
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  export DEEPSPEED_DIST_BACKEND="${DEEPSPEED_DIST_BACKEND:-gloo}"
fi

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${RUNTIME_CACHE_ROOT}}"
export HF_HOME="${HF_HOME:-${RUNTIME_CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RUNTIME_CACHE_ROOT}/matplotlib}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${RUNTIME_CACHE_ROOT}/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${RUNTIME_CACHE_ROOT}/triton}"

mkdir -p "${RUNTIME_CACHE_ROOT}" "${ARTIFACT_ROOT}" "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}"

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
if [[ "${SINGLE_GPU_DEEPSPEED_GLOO}" == "1" ]]; then
  NUM_GPUS=1
fi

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
