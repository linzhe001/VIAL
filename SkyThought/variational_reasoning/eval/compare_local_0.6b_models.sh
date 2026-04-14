#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)

AUTODL_ENV_FILE="${AUTODL_ENV_FILE:-${ROOT_DIR}/variational_reasoning/.autodl.env}"
if [[ -f "${AUTODL_ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${AUTODL_ENV_FILE}"
  set +a
fi

resolve_executable() {
  local override="${1:-}"
  shift || true

  if [[ -n "${override}" ]]; then
    if [[ ! -x "${override}" ]]; then
      echo "Configured executable is not runnable: ${override}" >&2
      exit 1
    fi
    printf '%s\n' "${override}"
    return
  fi

  local candidate
  for candidate in "$@"; do
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return
    fi
  done

  echo "Missing required executable. Checked: $*" >&2
  exit 1
}

AUTODL_DATA_ROOT="${AUTODL_DATA_ROOT:-/root/autodl-fs}"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-${AUTODL_DATA_ROOT}/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${RUNTIME_CACHE_ROOT}}"
export HF_HOME="${HF_HOME:-${RUNTIME_CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RUNTIME_CACHE_ROOT}/matplotlib}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${RUNTIME_CACHE_ROOT}/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${RUNTIME_CACHE_ROOT}/triton}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

SKYTHOUGHT_BIN="$(
  resolve_executable "${SKYTHOUGHT_BIN:-}" \
    "/root/miniconda3/envs/llama_factory/bin/skythought" \
    "/root/miniconda3/envs/skythought/bin/skythought" \
    "${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/skythought" \
    "${ROOT_DIR}/.miniforge3/envs/skythought/bin/skythought"
)"
PYTHON_BIN="$(
  resolve_executable "${PYTHON_BIN:-${SKYTHOUGHT_PYTHON:-}}" \
    "/root/miniconda3/envs/llama_factory/bin/python" \
    "/root/miniconda3/envs/skythought/bin/python" \
    "${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/python" \
    "${ROOT_DIR}/.miniforge3/envs/skythought/bin/python"
)"

# Match variational_reasoning/run-local-0.6b-gml-4096-after-4samples-autodl.sh.
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${BASE_MODEL:-${QWEN_BASE_MODEL:-${ROOT_DIR}/models/Qwen3-0.6B}}}"
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${INITIAL_MODEL:-${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B-4096}}"
FINAL_MODEL_PATH="${FINAL_MODEL_PATH:-${FINAL_MODEL:-${AUTODL_OUTPUT_ROOT}/Variational-Reasoning-0.6B-GML-4096}}"

has_model_weights() {
  local path="$1"
  [[ -f "${path}/model.safetensors" || -f "${path}/pytorch_model.bin" ]] && return 0
  compgen -G "${path}/*.safetensors" >/dev/null && return 0
  compgen -G "${path}/pytorch_model-*.bin" >/dev/null && return 0
  return 1
}

require_model_dir() {
  local label="$1"
  local path="$2"

  if [[ ! -d "${path}" ]]; then
    echo "Missing ${label} model directory: ${path}" >&2
    exit 1
  fi
  if [[ ! -f "${path}/config.json" ]]; then
    echo "Missing ${label} config.json: ${path}/config.json" >&2
    exit 1
  fi
  if ! has_model_weights "${path}"; then
    echo "Missing ${label} model weights under: ${path}" >&2
    exit 1
  fi
}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

detect_tensor_parallel_size() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
    printf '%s\n' "${#visible_devices[@]}"
    return
  fi

  "${PYTHON_BIN}" -c 'import torch; print(max(torch.cuda.device_count(), 1))'
}

DETECTED_TP="$(detect_tensor_parallel_size)"
BACKEND="${BACKEND:-vllm}"
BACKEND_ARGS="${BACKEND_ARGS:-tensor_parallel_size=${DETECTED_TP},dtype=bfloat16}"

SEED="${SEED:-41}"
BENCHMARK_SET="${BENCHMARK_SET:-core}"
MODEL_KEYS="${MODEL_KEYS:-${MODELS:-base initial final}}"
OVERWRITE="${OVERWRITE:-1}"
DRY_RUN="${DRY_RUN:-0}"
AS_TEST="${AS_TEST:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SLEEP_SECONDS="${SLEEP_SECONDS:-10}"

DEFAULT_N="${DEFAULT_N:-1}"
MATH_N="${MATH_N:-${DEFAULT_N}}"
OLYMPIAD_N="${OLYMPIAD_N:-${DEFAULT_N}}"
MMLU_N="${MMLU_N:-1}"
AIME_N="${AIME_N:-${DEFAULT_N}}"
AMC_N="${AMC_N:-${DEFAULT_N}}"
GPQA_N="${GPQA_N:-${DEFAULT_N}}"
LIVECODEBENCH_N="${LIVECODEBENCH_N:-${DEFAULT_N}}"

RUN_AIME_BON="${RUN_AIME_BON:-0}"
AIME_BON_N="${AIME_BON_N:-32}"
AIME_BON_TASKS="${AIME_BON_TASKS:-aime24 aime25}"

DEFAULT_REASONING_ASSISTANT_PREFILL=$'<|begin_of_thought|>\n\n'
REASONING_ASSISTANT_PREFILL="${REASONING_ASSISTANT_PREFILL:-$DEFAULT_REASONING_ASSISTANT_PREFILL}"
SAMPLING_PROFILE="${SAMPLING_PROFILE:-deterministic}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
SAMPLING_PARAMS_WAS_SET="${SAMPLING_PARAMS+x}"

if [[ -n "${SAMPLING_PARAMS:-}" ]]; then
  SAMPLING_PARAMS="${SAMPLING_PARAMS}"
else
  case "${SAMPLING_PROFILE}" in
    deterministic)
      SAMPLING_PARAMS="temperature=0.0,top_p=1.0,max_tokens=${MAX_TOKENS},stop=['<|end_of_solution|>']"
      ;;
    sampling)
      SAMPLING_PARAMS="temperature=0.7,top_p=1.0,max_tokens=${MAX_TOKENS},stop=['<|end_of_solution|>']"
      ;;
    *)
      echo "Unknown SAMPLING_PROFILE=${SAMPLING_PROFILE}. Use deterministic or sampling." >&2
      exit 1
      ;;
  esac
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_BASE="${RESULT_BASE:-${AUTODL_OUTPUT_ROOT}/eval/results_compare_local_0.6b_gml_4096_${TIMESTAMP}}"

build_tasks() {
  if [[ "$#" -gt 0 ]]; then
    printf '%s\n' "$@"
    return
  fi

  if [[ -n "${TASKS:-}" ]]; then
    local task
    for task in ${TASKS}; do
      printf '%s\n' "${task}"
    done
    return
  fi

  case "${BENCHMARK_SET}" in
    quick)
      printf '%s\n' math500 aime24
      ;;
    core|default)
      printf '%s\n' math500 olympiadbench_math_en mmlu_pro aime24
      ;;
    extended)
      printf '%s\n' math500 olympiadbench_math_en mmlu_pro aime24 aime25 amc23 gpqa_diamond
      ;;
    full)
      printf '%s\n' \
        math500 \
        olympiadbench_math_en \
        mmlu_pro \
        aime24 \
        aime25 \
        amc23 \
        gpqa_diamond \
        livecodebench_easy \
        livecodebench_medium \
        livecodebench_hard
      ;;
    *)
      echo "Unsupported BENCHMARK_SET=${BENCHMARK_SET}. Use quick, core, extended, full, or pass tasks as args." >&2
      exit 1
      ;;
  esac
}

task_n() {
  local task="$1"
  case "${task}" in
    math500)
      printf '%s\n' "${MATH_N}"
      ;;
    olympiadbench_math_en)
      printf '%s\n' "${OLYMPIAD_N}"
      ;;
    mmlu_pro)
      printf '%s\n' "${MMLU_N}"
      ;;
    aime24|aime25|aime25_1|aime25_2)
      printf '%s\n' "${AIME_N}"
      ;;
    amc23)
      printf '%s\n' "${AMC_N}"
      ;;
    gpqa_diamond)
      printf '%s\n' "${GPQA_N}"
      ;;
    livecodebench|livecodebench_easy|livecodebench_medium|livecodebench_hard)
      printf '%s\n' "${LIVECODEBENCH_N}"
      ;;
    *)
      printf '%s\n' "${DEFAULT_N}"
      ;;
  esac
}

model_config() {
  local model_key="$1"
  CONFIG_ASSISTANT_PREFILL=""

  case "${model_key}" in
    base|qwen_base)
      CONFIG_MODEL_NAME="base_qwen3_0.6b"
      CONFIG_MODEL_PATH="${BASE_MODEL_PATH}"
      CONFIG_PROMPT_NAME="qwen_cot"
      ;;
    initial|initial_reasoning)
      CONFIG_MODEL_NAME="initial_reasoning_0.6b_4096"
      CONFIG_MODEL_PATH="${INITIAL_MODEL_PATH}"
      CONFIG_PROMPT_NAME="skythought"
      CONFIG_ASSISTANT_PREFILL="${REASONING_ASSISTANT_PREFILL}"
      ;;
    final|final_reasoning)
      CONFIG_MODEL_NAME="final_reasoning_0.6b_gml_4096"
      CONFIG_MODEL_PATH="${FINAL_MODEL_PATH}"
      CONFIG_PROMPT_NAME="skythought"
      CONFIG_ASSISTANT_PREFILL="${REASONING_ASSISTANT_PREFILL}"
      ;;
    *)
      echo "Unsupported model key: ${model_key}. Use MODEL_KEYS='base initial final'." >&2
      exit 1
      ;;
  esac
}


run_eval() {
  local model_key="$1"
  local task="$2"
  local sample_count="$3"
  local model_name model_path prompt_name assistant_prefill
  local overwrite_flag=()
  local test_flag=()
  local extra_eval_args=()

  model_config "${model_key}"
  model_name="${CONFIG_MODEL_NAME}"
  model_path="${CONFIG_MODEL_PATH}"
  prompt_name="${CONFIG_PROMPT_NAME}"
  assistant_prefill="${CONFIG_ASSISTANT_PREFILL}"

  local result_dir="${RESULT_BASE}/${model_name}/${task}_n${sample_count}"
  local cmd=(
    env
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
    XDG_CACHE_HOME="${XDG_CACHE_HOME}"
    HF_HOME="${HF_HOME}"
    HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
    HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
    TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
    MPLCONFIGDIR="${MPLCONFIGDIR}"
    TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR}"
    TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
    VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD}"
    "${SKYTHOUGHT_BIN}" evaluate
    --model "${model_path}"
    --task "${task}"
    --backend "${BACKEND}"
    --backend-args "${BACKEND_ARGS}"
    --sampling-params "${SAMPLING_PARAMS}"
    --n "${sample_count}"
    --seed "${SEED}"
    --system-prompt-name "${prompt_name}"
    --batch-size "${BATCH_SIZE}"
    --result-dir "${result_dir}"
  )

  if [[ "${OVERWRITE}" == "1" ]]; then
    overwrite_flag+=(--overwrite)
  fi
  if [[ "${AS_TEST}" == "1" ]]; then
    test_flag+=(--as-test)
  fi
  if [[ -n "${assistant_prefill}" ]]; then
    cmd+=(--assistant-prefill "${assistant_prefill}")
  fi
  if [[ -n "${EXTRA_EVAL_ARGS:-}" ]]; then
    read -r -a extra_eval_args <<< "${EXTRA_EVAL_ARGS}"
  fi
  cmd+=("${overwrite_flag[@]}" "${test_flag[@]}" "${extra_eval_args[@]}")

  echo
  echo "[run] model=${model_name} task=${task} n=${sample_count}"
  echo "[run] result_dir=${result_dir}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi

  "${cmd[@]}"

  local summary_path
  summary_path=$(find "${result_dir}" -name summary.json -print -quit 2>/dev/null || true)
  if [[ -n "${summary_path}" ]]; then
    echo "[done] summary=${summary_path}"
  else
    echo "[done] summary.json not found under ${result_dir}" >&2
  fi

  sleep "${SLEEP_SECONDS}"
}

mkdir -p "${RESULT_BASE}" "${RUNTIME_CACHE_ROOT}" "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}"

require_model_dir "base" "${BASE_MODEL_PATH}"
require_model_dir "initial" "${INITIAL_MODEL_PATH}"
require_model_dir "final" "${FINAL_MODEL_PATH}"

mapfile -t MAIN_TASKS < <(build_tasks "$@")
read -r -a RUN_MODELS <<< "${MODEL_KEYS}"
read -r -a BON_TASKS <<< "${AIME_BON_TASKS}"

cat <<EOF_CONFIG
Result base: ${RESULT_BASE}
Benchmark set: ${BENCHMARK_SET}
Tasks: ${MAIN_TASKS[*]}
Models: ${RUN_MODELS[*]}
Seed: ${SEED}
Backend: ${BACKEND}
Backend args: ${BACKEND_ARGS}
Sampling profile: ${SAMPLING_PROFILE}
Sampling params: ${SAMPLING_PARAMS}
AS_TEST=${AS_TEST}, DRY_RUN=${DRY_RUN}, OVERWRITE=${OVERWRITE}, BATCH_SIZE=${BATCH_SIZE}
DEFAULT_N=${DEFAULT_N}, MATH_N=${MATH_N}, OLYMPIAD_N=${OLYMPIAD_N}, MMLU_N=${MMLU_N}, AIME_N=${AIME_N}, AMC_N=${AMC_N}, GPQA_N=${GPQA_N}, LIVECODEBENCH_N=${LIVECODEBENCH_N}
RUN_AIME_BON=${RUN_AIME_BON}, AIME_BON_N=${AIME_BON_N}, AIME_BON_TASKS=${AIME_BON_TASKS}

Model paths:
  base    -> ${BASE_MODEL_PATH}
  initial -> ${INITIAL_MODEL_PATH}
  final   -> ${FINAL_MODEL_PATH}
EOF_CONFIG

for task in "${MAIN_TASKS[@]}"; do
  n="$(task_n "${task}")"
  for model_key in "${RUN_MODELS[@]}"; do
    run_eval "${model_key}" "${task}" "${n}"
  done
done

if [[ "${RUN_AIME_BON}" == "1" ]]; then
  if [[ "${SAMPLING_PROFILE}" == "deterministic" && -z "${SAMPLING_PARAMS_WAS_SET}" ]]; then
    echo "[warn] RUN_AIME_BON=1 with deterministic sampling will produce duplicate samples. Prefer SAMPLING_PROFILE=sampling." >&2
  fi

  for task in "${BON_TASKS[@]}"; do
    for model_key in "${RUN_MODELS[@]}"; do
      run_eval "${model_key}" "${task}" "${AIME_BON_N}"
    done
  done
fi

echo
echo "All evaluations completed."
echo "Results written under: ${RESULT_BASE}"
echo "Summary files:"
find "${RESULT_BASE}" -name summary.json -print | sort
