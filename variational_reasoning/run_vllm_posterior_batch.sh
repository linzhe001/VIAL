#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="${ROOT_DIR}/variational_reasoning/sample_from_variational_posterior.py"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-/root/autodl-fs/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"
POSTERIOR_MODEL="${POSTERIOR_MODEL:-${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B}"
SEEDS="${SEEDS:-0 1 2 3}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning}"
POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-auto}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
POSTERIOR_SAMPLE_MAX_TOKENS="${POSTERIOR_SAMPLE_MAX_TOKENS:-}"
POSTERIOR_SAMPLE_BATCH_SIZE="${POSTERIOR_SAMPLE_BATCH_SIZE:-}"
POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION="${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION:-}"

resolve_skythought_python() {
  if [[ -n "${SKYTHOUGHT_PYTHON:-}" ]]; then
    printf '%s\n' "${SKYTHOUGHT_PYTHON}"
    return
  fi

  local candidates=(
    "${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/python"
    "${ROOT_DIR}/.miniforge3/envs/skythought/bin/python"
    "/root/miniconda3/envs/skythought_latest/bin/python"
    "/root/miniconda3/envs/skythought/bin/python"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return
    fi
  done

  echo "Missing SkyThought python. Set SKYTHOUGHT_PYTHON or install skythought in /root/miniconda3/envs/skythought." >&2
  exit 1
}

is_complete_dataset_dir() {
  local path="$1"
  [[ -f "${path}/dataset_dict.json" && -f "${path}/train/state.json" ]]
}

count_words() {
  local count=0
  local item
  for item in $1; do
    count=$((count + 1))
  done
  printf '%s\n' "${count}"
}

PYTHON_BIN="$(resolve_skythought_python)"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${RUNTIME_CACHE_ROOT}}"
export HF_HOME="${HF_HOME:-${RUNTIME_CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RUNTIME_CACHE_ROOT}/matplotlib}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${RUNTIME_CACHE_ROOT}/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${RUNTIME_CACHE_ROOT}/triton}"

mkdir -p "${RUNTIME_CACHE_ROOT}" "${ARTIFACT_ROOT}" "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}"

sample_args=()
if [[ -n "${POSTERIOR_SAMPLE_MAX_TOKENS}" ]]; then
  sample_args+=(--max_tokens "${POSTERIOR_SAMPLE_MAX_TOKENS}")
fi
if [[ -n "${POSTERIOR_SAMPLE_BATCH_SIZE}" ]]; then
  sample_args+=(--batch_size "${POSTERIOR_SAMPLE_BATCH_SIZE}")
fi
if [[ -n "${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION}" ]]; then
  sample_args+=(--gpu_memory_utilization "${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION}")
fi

if [[ "${POSTERIOR_SAMPLE_BACKEND}" == "transformers" ]]; then
  effective_max_tokens="${POSTERIOR_SAMPLE_MAX_TOKENS:-4096}"
  effective_batch_size="${POSTERIOR_SAMPLE_BATCH_SIZE:-4}"
  seed_count="$(count_words "${SEEDS}")"
  printf '[info] posterior_sample backend=%s seeds=%s batch_size=%s max_tokens=%s\n' \
    "${POSTERIOR_SAMPLE_BACKEND}" "${seed_count}" "${effective_batch_size}" "${effective_max_tokens}"
  if [[ -z "${POSTERIOR_SAMPLE_MAX_TOKENS}" && "${effective_max_tokens}" -gt 4096 ]]; then
    echo "[warn] transformers backend is using a large max_tokens setting. This is expensive for large sample counts." >&2
  fi
  if [[ "${seed_count}" -gt 1 ]]; then
    echo "[warn] max_samples applies per seed. Total posterior generations scale with the number of seeds and are run serially." >&2
  fi
fi

for seed in ${SEEDS}; do
  out_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL}")-${seed}"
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
  "${PYTHON_BIN}" "${SCRIPT_PATH}" \
    --backend "${POSTERIOR_SAMPLE_BACKEND}" \
    --posterior_name "${POSTERIOR_MODEL}" \
    --seed "${seed}" \
    --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}" \
    --output_dir "${out_dir}" \
    "${sample_args[@]}" \
    "$@"
  echo "[done] seed=${seed} $(date -Is)"
done
