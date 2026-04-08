#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/.." && pwd)

SKYTHOUGHT_BIN="${SKYTHOUGHT_BIN:-${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/skythought}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/python}"

BASE_MODEL="${BASE_MODEL:-${ROOT_DIR}/models/Qwen3-0.6B-Base}"
INITIAL_MODEL="${INITIAL_MODEL:-${ROOT_DIR}/LLaMA-Factory/output/Initial-Reasoning-0.6B-4096-2048}"
FINAL_MODEL="${FINAL_MODEL:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Reasoning-0.6B-GML-4096-2048}"

RESULT_BASE="${RESULT_BASE:-${ROOT_DIR}/SkyThought/variational_reasoning/eval/results_compare_0.6b}"
BENCHMARK_SET="${BENCHMARK_SET:-core}"
SEED="${SEED:-41}"
OVERWRITE="${OVERWRITE:-1}"

DEFAULT_N="${DEFAULT_N:-1}"
AIME_N="${AIME_N:-1}"
AMC_N="${AMC_N:-1}"
GPQA_N="${GPQA_N:-1}"
LIVECODEBENCH_N="${LIVECODEBENCH_N:-1}"

DEFAULT_REASONING_ASSISTANT_PREFILL=$'<|begin_of_thought|>\n\n'
REASONING_ASSISTANT_PREFILL="${REASONING_ASSISTANT_PREFILL:-$DEFAULT_REASONING_ASSISTANT_PREFILL}"
SAMPLING_PROFILE="${SAMPLING_PROFILE:-deterministic}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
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

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
  DETECTED_TP="${#visible_devices[@]}"
else
  DETECTED_TP="$("${PYTHON_BIN}" -c 'import torch; print(max(torch.cuda.device_count(), 1))')"
fi

BACKEND_ARGS="${BACKEND_ARGS:-tensor_parallel_size=${DETECTED_TP},dtype=bfloat16}"

if [[ ! -x "${SKYTHOUGHT_BIN}" ]]; then
  echo "Missing skythought binary: ${SKYTHOUGHT_BIN}" >&2
  exit 1
fi

for model_dir in "${BASE_MODEL}" "${INITIAL_MODEL}" "${FINAL_MODEL}"; do
  if [[ ! -d "${model_dir}" ]]; then
    echo "Missing model directory: ${model_dir}" >&2
    exit 1
  fi
done

task_n() {
  local task="$1"
  case "${task}" in
    aime24|aime25)
      printf '%s\n' "${AIME_N}"
      ;;
    amc23)
      printf '%s\n' "${AMC_N}"
      ;;
    gpqa_diamond)
      printf '%s\n' "${GPQA_N}"
      ;;
    livecodebench_easy|livecodebench_medium|livecodebench_hard)
      printf '%s\n' "${LIVECODEBENCH_N}"
      ;;
    *)
      printf '%s\n' "${DEFAULT_N}"
      ;;
  esac
}

build_tasks() {
  if [[ "$#" -gt 0 ]]; then
    printf '%s\n' "$@"
    return
  fi

  case "${BENCHMARK_SET}" in
    core)
      printf '%s\n' \
        math500 \
        olympiadbench_math_en \
        mmlu_pro \
        aime24
      ;;
    extended)
      printf '%s\n' \
        math500 \
        olympiadbench_math_en \
        mmlu_pro \
        aime24 \
        aime25 \
        amc23
      ;;
    full)
      printf '%s\n' \
        math500 \
        olympiadbench_math_en \
        mmlu_pro \
        aime24 \
        aime25 \
        amc23 \
        gpqa_diamond
      ;;
    *)
      echo "Unknown BENCHMARK_SET=${BENCHMARK_SET}. Use core, extended, full, or pass tasks as args." >&2
      exit 1
      ;;
  esac
}

run_eval() {
  local alias="$1"
  local model_path="$2"
  local system_prompt_template="$3"
  local assistant_prefill="${4:-}"
  local task="$5"
  local n="$6"
  local result_dir="${RESULT_BASE}/${alias}/${task}"
  local overwrite_flag=()
  local prompt_args=(
    --system-prompt-name "${system_prompt_template}"
  )

  if [[ "${OVERWRITE}" == "1" ]]; then
    overwrite_flag+=(--overwrite)
  fi

  if [[ -n "${assistant_prefill}" ]]; then
    prompt_args+=(
      --assistant-prefill "${assistant_prefill}"
    )
  fi

  echo
  echo "==> ${alias} | ${task} | n=${n}"
  "${SKYTHOUGHT_BIN}" evaluate \
    --model "${model_path}" \
    --task "${task}" \
    --backend vllm \
    --backend-args "${BACKEND_ARGS}" \
    --sampling-params "${SAMPLING_PARAMS}" \
    --n "${n}" \
    --seed "${SEED}" \
    "${prompt_args[@]}" \
    "${overwrite_flag[@]}" \
    --result-dir "${result_dir}"
}

print_config() {
  cat <<EOF
Result base: ${RESULT_BASE}
Benchmark set: ${BENCHMARK_SET}
Seed: ${SEED}
Backend args: ${BACKEND_ARGS}
Sampling params: ${SAMPLING_PARAMS}
Sampling profile: ${SAMPLING_PROFILE}
Max tokens: ${MAX_TOKENS}
DEFAULT_N=${DEFAULT_N}, AIME_N=${AIME_N}, AMC_N=${AMC_N}, GPQA_N=${GPQA_N}, LIVECODEBENCH_N=${LIVECODEBENCH_N}

Models:
  base    -> ${BASE_MODEL}
  initial -> ${INITIAL_MODEL}
  final   -> ${FINAL_MODEL}
EOF
}

mapfile -t TASKS < <(build_tasks "$@")

mkdir -p "${RESULT_BASE}"
print_config

for task in "${TASKS[@]}"; do
  n="$(task_n "${task}")"
  run_eval "base_qwen3_0.6b" "${BASE_MODEL}" "qwen_cot" "" "${task}" "${n}"
  run_eval "initial_reasoning_0.6b_4096_2048" "${INITIAL_MODEL}" "skythought" "${REASONING_ASSISTANT_PREFILL}" "${task}" "${n}"
  run_eval "final_reasoning_0.6b_gml_4096_2048" "${FINAL_MODEL}" "skythought" "${REASONING_ASSISTANT_PREFILL}" "${task}" "${n}"
done

echo
echo "Finished. Summary files:"
find "${RESULT_BASE}" -name summary.json -print | sort
