#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)
SKYTHOUGHT_BIN="${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/skythought"

if [[ ! -x "${SKYTHOUGHT_BIN}" ]]; then
  echo "Missing skythought binary: ${SKYTHOUGHT_BIN}" >&2
  exit 1
fi

QWEN_BASE_MODEL="${QWEN_BASE_MODEL:-${ROOT_DIR}/models/Qwen3-0.6B-Base}"
INITIAL_MODEL="${INITIAL_MODEL:-${ROOT_DIR}/LLaMA-Factory/output/Initial-Reasoning-0.6B-4096-2048}"
FINAL_MODEL="${FINAL_MODEL:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Reasoning-0.6B-GML-4096-2048}"

for model_path in "${QWEN_BASE_MODEL}" "${INITIAL_MODEL}" "${FINAL_MODEL}"; do
  if [[ ! -d "${model_path}" ]]; then
    echo "Missing model directory: ${model_path}" >&2
    exit 1
  fi
done

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BACKEND_ARGS="${BACKEND_ARGS:-tensor_parallel_size=1,dtype=bfloat16}"
SAMPLING_PARAMS="${SAMPLING_PARAMS:-temperature=0.7,top_p=1.0,max_tokens=38912,stop=['<|end_of_solution|>']}"
SEED="${SEED:-41}"
N="${N:-1}"
RUN_AIME_BON="${RUN_AIME_BON:-0}"
AIME_BON_N="${AIME_BON_N:-32}"
BENCHMARK_SET="${BENCHMARK_SET:-default}"
SLEEP_SECONDS="${SLEEP_SECONDS:-10}"
DRY_RUN="${DRY_RUN:-0}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_BASE="${RESULT_BASE:-${SCRIPT_DIR}/results_compare_local_0.6b_${TIMESTAMP}}"
mkdir -p "${RESULT_BASE}"

if [[ -n "${TASKS:-}" ]]; then
  read -r -a MAIN_TASKS <<< "${TASKS}"
else
  case "${BENCHMARK_SET}" in
    quick)
      MAIN_TASKS=(math500 aime24)
      ;;
    default)
      MAIN_TASKS=(math500 olympiadbench_math_en mmlu_pro aime24)
      ;;
    full)
      MAIN_TASKS=(math500 olympiadbench_math_en mmlu_pro aime24 aime25 amc23)
      ;;
    *)
      echo "Unsupported BENCHMARK_SET: ${BENCHMARK_SET}" >&2
      exit 1
      ;;
  esac
fi

if [[ -n "${AIME_BON_TASKS:-}" ]]; then
  read -r -a BON_TASKS <<< "${AIME_BON_TASKS}"
else
  BON_TASKS=(aime24)
fi

run_eval() {
  local model_key="$1"
  local task="$2"
  local sample_count="$3"

  local model_name
  local model_path
  local prompt_name
  local assistant_prefill=""

  case "${model_key}" in
    qwen_base)
      model_name="qwen3_base"
      model_path="${QWEN_BASE_MODEL}"
      prompt_name="qwen_cot"
      ;;
    initial)
      model_name="initial_reasoning"
      model_path="${INITIAL_MODEL}"
      prompt_name="skythought"
      assistant_prefill=$'<|begin_of_thought|>\n\n'
      ;;
    final)
      model_name="final_reasoning"
      model_path="${FINAL_MODEL}"
      prompt_name="skythought"
      assistant_prefill=$'<|begin_of_thought|>\n\n'
      ;;
    *)
      echo "Unsupported model key: ${model_key}" >&2
      exit 1
      ;;
  esac

  local result_dir="${RESULT_BASE}/${task}/${model_name}_n${sample_count}"
  local cmd=(
    env
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
    "${SKYTHOUGHT_BIN}" evaluate
    --model "${model_path}"
    --task "${task}"
    --backend vllm
    --backend-args "${BACKEND_ARGS}"
    --sampling-params "${SAMPLING_PARAMS}"
    --n "${sample_count}"
    --seed "${SEED}"
    --system-prompt-name "${prompt_name}"
    --overwrite
    --result-dir "${result_dir}"
  )

  if [[ -n "${assistant_prefill}" ]]; then
    cmd+=(--assistant-prefill "${assistant_prefill}")
  fi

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

echo "Result base: ${RESULT_BASE}"
echo "Main tasks: ${MAIN_TASKS[*]}"
echo "Main n: ${N}"
echo "AIME best-of-n enabled: ${RUN_AIME_BON}"
if [[ "${RUN_AIME_BON}" == "1" ]]; then
  echo "AIME best-of-n tasks: ${BON_TASKS[*]}"
  echo "AIME best-of-n n: ${AIME_BON_N}"
fi

for task in "${MAIN_TASKS[@]}"; do
  run_eval qwen_base "${task}" "${N}"
  run_eval initial "${task}" "${N}"
  run_eval final "${task}" "${N}"
done

if [[ "${RUN_AIME_BON}" == "1" ]]; then
  for task in "${BON_TASKS[@]}"; do
    run_eval qwen_base "${task}" "${AIME_BON_N}"
    run_eval initial "${task}" "${AIME_BON_N}"
    run_eval final "${task}" "${AIME_BON_N}"
  done
fi

echo
echo "All evaluations completed."
echo "Results written under: ${RESULT_BASE}"
