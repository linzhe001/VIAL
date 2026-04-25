#!/usr/bin/env bash

set -euo pipefail

# Evaluate BreaKHis VLM subtype classification: base vs posterior vs final GML.
#
# Runs evaluate_breakhis_vlm.py for each model with patient-level test split,
# then prints a comparison table.
#
# Usage:
#   bash variational_reasoning/run-eval-breakhis-autodl.sh
#   START_IN_SCREEN=1 bash variational_reasoning/run-eval-breakhis-autodl.sh
#   MAX_SAMPLES=4 bash variational_reasoning/run-eval-breakhis-autodl.sh   # smoke

# -----------------------------------------------------------------------------
# 0. Fixed paths and runtime constants
# -----------------------------------------------------------------------------

readonly ROOT_DIR="/root/VIAL"
readonly SKYTHOUGHT_PYTHON="/autodl-fs/data/envs/verl/bin/python"
readonly TASK_CONFIG_PATH="/root/VIAL/variational_reasoning/breakhis_task_config.yaml"
readonly DATASET_PATH="/autodl-fs/data/datasets/breakhis_variational_posterior"
readonly EVAL_SCRIPT="${ROOT_DIR}/variational_reasoning/evaluate_breakhis_vlm.py"

# Models to evaluate (in order).
readonly BASE_MODEL="/root/VIAL/models/Qwen3-VL-2B-Thinking"
readonly POSTERIOR_MODEL="/autodl-fs/data/output/Variational-Posterior-Qwen3-VL-2B"
readonly FINAL_MODEL="/autodl-fs/data/output/Variational-Reasoning-Qwen3-VL-2B-GML"

# Output.
readonly EVAL_OUTPUT_ROOT="/autodl-fs/data/output/eval/breakhis_vlm"

# Eval knobs.
readonly TEST_RATIO="0.2"
readonly SPLIT_SEED="42"
readonly TEMPERATURE="0.0"
readonly MAX_TOKENS="4096"
readonly TENSOR_PARALLEL_SIZE="1"
readonly GPU_MEMORY_UTILIZATION="0.9"
readonly IMAGE_MAX_PIXELS="589824"
readonly IMAGE_MIN_PIXELS="1024"
readonly LIMIT_MM_PER_PROMPT='{"image": 1}'
# PROMPT_STYLE is now per-model; see evaluate_model() calls below.

# Override via env vars.
MAX_SAMPLES="${MAX_SAMPLES:-}"
START_IN_SCREEN="${START_IN_SCREEN:-0}"

# -----------------------------------------------------------------------------
# 0b. Environment exports (must match training script conventions)
# -----------------------------------------------------------------------------

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export DISABLE_VERSION_CHECK="1"

readonly RUNTIME_CACHE_ROOT="/autodl-fs/data/output/.cache"
export XDG_CACHE_HOME="${RUNTIME_CACHE_ROOT}"
export HF_HOME="${RUNTIME_CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_EXTENSIONS_DIR="${RUNTIME_CACHE_ROOT}/torch_extensions"
export TRITON_CACHE_DIR="${RUNTIME_CACHE_ROOT}/triton"

export PATH="$(dirname "${SKYTHOUGHT_PYTHON}"):${PATH}"

# -----------------------------------------------------------------------------
# Optional screen launcher
# -----------------------------------------------------------------------------

if [[ "${START_IN_SCREEN}" == "1" && -z "${STY:-}" ]]; then
  screen_session_name="${SCREEN_SESSION_NAME:-breakhis_eval}"
  screen_log_dir="/autodl-fs/data/output/logs"
  screen_log_file="${screen_log_dir}/breakhis_eval_$(date +%Y%m%d_%H%M%S).log"

  if ! command -v screen >/dev/null 2>&1; then
    echo "screen is not installed." >&2; exit 1
  fi

  mkdir -p "${screen_log_dir}"
  screen -S "${screen_session_name}" -dm bash -lc \
    "cd '${ROOT_DIR}' && START_IN_SCREEN=0 bash '${ROOT_DIR}/variational_reasoning/run-eval-breakhis-autodl.sh' 2>&1 | tee -a '${screen_log_file}'"
  echo "Started screen session: ${screen_session_name}"
  echo "Attach: screen -r ${screen_session_name}"
  echo "Log: ${screen_log_file}"
  exit 0
fi

# -----------------------------------------------------------------------------
# 1. Helper functions
# -----------------------------------------------------------------------------

evaluate_model() {
  local model_path="$1"
  local prompt_style="$2"
  local use_hint="$3"
  local model_name
  model_name="$(basename "${model_path}")"
  local output_dir="${EVAL_OUTPUT_ROOT}/${model_name}"

  echo "================================================================"
  echo "[eval] model: ${model_name}"
  echo "[eval] prompt_style: ${prompt_style}"
  echo "[eval] use_hint: ${use_hint}"
  echo "[eval] output: ${output_dir}"
  echo "================================================================"

  local -a cmd=(
    "${SKYTHOUGHT_PYTHON}" "${EVAL_SCRIPT}"
    --model_path "${model_path}"
    --dataset_path "${DATASET_PATH}"
    --task_config "${TASK_CONFIG_PATH}"
    --prompt_style "${prompt_style}"
    --test_ratio "${TEST_RATIO}"
    --split_seed "${SPLIT_SEED}"
    --temperature "${TEMPERATURE}"
    --max_tokens "${MAX_TOKENS}"
    --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}"
    --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
    --image_max_pixels "${IMAGE_MAX_PIXELS}"
    --image_min_pixels "${IMAGE_MIN_PIXELS}"
    --limit_mm_per_prompt "${LIMIT_MM_PER_PROMPT}"
    --output_dir "${output_dir}"
    --skip_existing
  )

  if [[ "${use_hint}" == "1" ]]; then
    cmd+=(--use_hint)
  fi

  if [[ -n "${MAX_SAMPLES}" ]]; then
    cmd+=(--max_samples "${MAX_SAMPLES}")
  fi

  cd "${ROOT_DIR}"
  "${cmd[@]}"
}

# -----------------------------------------------------------------------------
# 2. Run evaluations
# -----------------------------------------------------------------------------

cd "${ROOT_DIR}"

echo "Starting BreaKHis VLM evaluation at $(date -Is)"
echo "Models: base, posterior, final-GML"
echo "Dataset: ${DATASET_PATH}"
echo "Output: ${EVAL_OUTPUT_ROOT}"
if [[ -n "${MAX_SAMPLES}" ]]; then
  echo "MAX_SAMPLES=${MAX_SAMPLES} (smoke mode)"
fi
echo ""

# Evaluate each model with its training-consistent prompt style.
#
#   Model              prompt_style    use_hint    reason
#   Base (no SFT)      final           no          zero-shot prompt, no training history
#   Posterior (Acc)    posterior       yes         trained with label hint
#   Final GML          final           no          trained without label hint
#
# Each step may take significant GPU time; we skip if results already exist.

if [[ -d "${BASE_MODEL}" ]]; then
  evaluate_model "${BASE_MODEL}" "final" "0"
else
  echo "[skip] base model directory not found: ${BASE_MODEL}"
fi

if [[ -d "${POSTERIOR_MODEL}" ]]; then
  evaluate_model "${POSTERIOR_MODEL}" "posterior" "1"
else
  echo "[skip] posterior model directory not found: ${POSTERIOR_MODEL}"
fi

if [[ -d "${FINAL_MODEL}" ]]; then
  evaluate_model "${FINAL_MODEL}" "final" "0"
else
  echo "[skip] final model directory not found: ${FINAL_MODEL}"
fi

# -----------------------------------------------------------------------------
# 3. Print comparison summary
# -----------------------------------------------------------------------------

echo ""
echo "================================================================"
echo "  BreaKHis VLM Evaluation Comparison"
echo "================================================================"
echo ""

printf "  %-40s %10s %10s %10s %10s\n" \
  "Model" "Overall" "Benign" "Malignant" "Invalid%"
echo "  $(printf '%.0s-' {1..80})"

for model in "${BASE_MODEL}" "${POSTERIOR_MODEL}" "${FINAL_MODEL}"; do
  model_name="$(basename "${model}")"
  results_file="${EVAL_OUTPUT_ROOT}/${model_name}/eval_results.json"

  if [[ -f "${results_file}" ]]; then
    overall=$(python3 -c "import json; d=json.load(open('${results_file}')); print(f\"{d['overall_accuracy']:.4f}\")")
    benign=$(python3 -c "import json; d=json.load(open('${results_file}')); b=d['binary_accuracy'].get('benign',{}); print(f\"{b.get('accuracy',0):.4f}\")")
    malignant=$(python3 -c "import json; d=json.load(open('${results_file}')); m=d['binary_accuracy'].get('malignant',{}); print(f\"{m.get('accuracy',0):.4f}\")")
    invalid=$(python3 -c "import json; d=json.load(open('${results_file}')); print(f\"{d['invalid_rate']:.2%}\")")
    printf "  %-40s %10s %10s %10s %10s\n" \
      "${model_name}" "${overall}" "${benign}" "${malignant}" "${invalid}"
  else
    printf "  %-40s %10s\n" "${model_name}" "(no results)"
  fi
done

echo ""
echo "Done at $(date -Is)"
