#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="${ROOT_DIR}/variational_reasoning/sample_from_variational_posterior.py"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-/root/autodl-fs/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"
POSTERIOR_MODEL="${POSTERIOR_MODEL:-${ROOT_DIR}/models/Qwen3-VL-2B-Thinking}"
POSTERIOR_SAMPLE_DATASET_PATH="${POSTERIOR_SAMPLE_DATASET_PATH:-${ROOT_DIR}/datasets/breakhis_variational_posterior}"
SEEDS="${SEEDS:-0 1 2 3}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
POSTERIOR_SAMPLE_MAX_TOKENS="${POSTERIOR_SAMPLE_MAX_TOKENS:-4096}"
POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION="${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION:-0.9}"
POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS="${POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS:-589824}"
POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS="${POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS:-1024}"
POSTERIOR_SAMPLE_ENFORCE_EAGER="${POSTERIOR_SAMPLE_ENFORCE_EAGER:-0}"
POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-vllm}"
POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT="${POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT:-}"
if [[ -z "${POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT}" ]]; then
  POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT='{"image": 1}'
fi

if [[ "${POSTERIOR_SAMPLE_BACKEND}" == "transformers" ]]; then
  PYTHON_BIN="${LLAMA_FACTORY_PYTHON:-/root/miniconda3/envs/llama_factory/bin/python}"
else
  PYTHON_BIN="${SKYTHOUGHT_PYTHON:-/root/miniconda3/envs/skythought/bin/python}"
fi
mkdir -p "${RUNTIME_CACHE_ROOT}" "${ARTIFACT_ROOT}"

for seed in ${SEEDS}; do
  out_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL}")-${seed}"
  echo "[run] seed=${seed} $(date -Is)"
  "${PYTHON_BIN}" "${SCRIPT_PATH}" \
    --posterior_name "${POSTERIOR_MODEL}" \
    --backend "${POSTERIOR_SAMPLE_BACKEND}" \
    --dataset_path "${POSTERIOR_SAMPLE_DATASET_PATH}" \
    --seed "${seed}" \
    --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}" \
    --gpu_memory_utilization "${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION}" \
    --max_tokens "${POSTERIOR_SAMPLE_MAX_TOKENS}" \
    --image_max_pixels "${POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS}" \
    --image_min_pixels "${POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS}" \
    --limit_mm_per_prompt "${POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT}" \
    --output_dir "${out_dir}" \
    $(if [[ "${POSTERIOR_SAMPLE_ENFORCE_EAGER}" == "1" ]]; then printf %s "--enforce_eager"; fi) \
    "$@"
  echo "[done] seed=${seed} $(date -Is)"
done
