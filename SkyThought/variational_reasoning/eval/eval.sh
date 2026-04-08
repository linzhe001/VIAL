#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)
# original env path: .miniforge3/envs/skythought/bin/skythought
# changed env path: .miniforge3/envs/skythought_latest/bin/skythought
SKYTHOUGHT_BIN="${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/skythought"

# original model: zhouxiangxin/Variational-Reasoning-4B-Acc
# changed model default: local LLaMA-Factory GML output for Qwen3-0.6B
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/LLaMA-Factory/output/Variational-Reasoning-0.6B-GML}"
RESULT_DIR="${RESULT_DIR:-${SCRIPT_DIR}/eval_results_0.6b}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
  DETECTED_TP="${#visible_devices[@]}"
else
  DETECTED_TP="$("${ROOT_DIR}/.miniforge3/envs/skythought_latest/bin/python" -c 'import torch; print(max(torch.cuda.device_count(), 1))')"
fi

# original backend args: tensor_parallel_size=4,dtype=float32
# changed backend args default: auto tensor_parallel_size + dtype=bfloat16
BACKEND_ARGS="${BACKEND_ARGS:-tensor_parallel_size=${DETECTED_TP},dtype=bfloat16}"
SAMPLING_PARAMS="${SAMPLING_PARAMS:-temperature=0.7,top_p=1.0,max_tokens=38912,stop=['<|end_of_solution|>']}"

if [[ "$#" -gt 0 ]]; then
  TASKS=("$@")
else
  TASKS=(
    olympiadbench_math_en
    math500
    mmlu_pro
    aime24
    aime25
    amc23
    gpqa_diamond
    livecodebench_easy
    livecodebench_medium
    livecodebench_hard
  )
fi

run_task() {
  local task="$1"
  local n

  case "${task}" in
    mmlu_pro)
      n=1
      ;;
    aime24|aime25|amc23)
      n=32
      ;;
    gpqa_diamond|livecodebench_easy|livecodebench_medium|livecodebench_hard)
      n=8
      ;;
    *)
      n=2
      ;;
  esac

  "${SKYTHOUGHT_BIN}" evaluate \
    --model "${MODEL_PATH}" \
    --task "${task}" \
    --backend vllm \
    --backend-args "${BACKEND_ARGS}" \
    --sampling-params "${SAMPLING_PARAMS}" \
    --n "${n}" \
    --overwrite \
    --result-dir "${RESULT_DIR}"
}

for task in "${TASKS[@]}"; do
  run_task "${task}"
  sleep 10
done
