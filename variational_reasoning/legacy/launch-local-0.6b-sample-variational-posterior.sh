#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/.." && pwd)
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${ROOT_DIR}/artifacts/variational_reasoning}"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Posterior-0.6B}"
SEEDS="${SEEDS:-0}"

resolve_skythought_python() {
  if [[ -n "${SKYTHOUGHT_PYTHON:-}" ]]; then
    printf '%s\n' "${SKYTHOUGHT_PYTHON}"
    return
  fi

  local candidate="${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/python"
  if [[ -x "${candidate}" ]]; then
    printf '%s\n' "${candidate}"
    return
  fi

  echo "Missing SkyThought latest python. Set SKYTHOUGHT_PYTHON or create .miniforge3/envs/skythought_latest." >&2
  exit 1
}

is_complete_dataset_dir() {
  local path="$1"
  [[ -f "${path}/dataset_dict.json" && -f "${path}/train/state.json" ]]
}

PYTHON_BIN="$(resolve_skythought_python)"

export XDG_CACHE_HOME="${ROOT_DIR}/.cache"
export HF_HOME="${ROOT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export MPLCONFIGDIR="${ROOT_DIR}/.cache/matplotlib"

mkdir -p "${ARTIFACT_ROOT}"

for seed in ${SEEDS}; do
  out_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${seed}"
  if is_complete_dataset_dir "${out_dir}"; then
    echo "[skip] seed=${seed} output exists: ${out_dir}"
    continue
  fi
  if [[ -e "${out_dir}" ]]; then
    echo "[error] incomplete output exists for seed=${seed}: ${out_dir}" >&2
    echo "Remove the directory and rerun the script." >&2
    exit 1
  fi

  echo "[run] seed=${seed} $(date -Is)"
  "${PYTHON_BIN}" "${ROOT_DIR}/variational_reasoning/sample_from_variational_posterior.py" \
    --backend transformers \
    --posterior_name "${POSTERIOR_MODEL_PATH}" \
    --seed "${seed}" \
    --output_dir "${out_dir}" \
    "$@"
  echo "[done] seed=${seed} $(date -Is)"
done
