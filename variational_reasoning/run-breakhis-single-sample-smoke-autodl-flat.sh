#!/usr/bin/env bash

set -euo pipefail

# Fully flattened, hardcoded BreaKHis/Qwen3-VL single-sample smoke train run.
#
# This script is meant for reading and debugging. It expands the effective smoke
# path of these nested wrappers into one linear file:
#
#   run-breakhis-single-sample-smoke-autodl.sh
#     -> run-local-0.6b-gml-smoke.sh
#       -> run-local-0.6b-gml-pipeline.sh
#
# This script keeps the 1-sample smoke dataset but follows the same training
# workflow as run-breakhis-full-train-autodl-flat.sh:
#   1. create a 1-sample BreaKHis dataset
#   2. train the variational posterior model on that dataset
#   3. sample posterior reasoning with the trained posterior model through vLLM
#   4. score the sampled thought with the initial model
#   5. score the sampled thought with the posterior model
#   6. build the 1-sample GML mix dataset
#   7. train the final GML reasoning model

# -----------------------------------------------------------------------------
# 0. Fixed paths and runtime constants
# -----------------------------------------------------------------------------

readonly ROOT_DIR="/root/VIAL"
readonly LLAMA_FACTORY_DIR="/root/VIAL/LLaMA-Factory"

# Python / distributed executables.
readonly LLAMA_FACTORY_PYTHON="/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python"
readonly LLAMA_FACTORY_TORCHRUN="/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun"
readonly LLAMA_FACTORY_DEEPSPEED="/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed"
readonly SKYTHOUGHT_PYTHON="/autodl-fs/data/envs/verl/bin/python"

# Data/model paths.
readonly RAW_BREAKHIS_ROOT="/autodl-fs/data/BreakHis_data"
readonly BASE_MODEL_PATH="/root/VIAL/models/Qwen3-VL-2B-Thinking"
readonly TASK_CONFIG_PATH="/root/VIAL/variational_reasoning/breakhis_task_config.yaml"

# Output layout.
readonly AUTODL_DATA_ROOT="/autodl-fs/data"
readonly AUTODL_OUTPUT_ROOT="/autodl-fs/data/output"
readonly RUNTIME_CACHE_ROOT="/autodl-fs/data/output/.cache"
readonly SMOKE_DATASET_PATH="/autodl-fs/data/datasets/breakhis_variational_posterior_smoke_1"
readonly ARTIFACT_ROOT="/autodl-fs/data/output/artifacts/variational_reasoning_smoke"
readonly POSTERIOR_MODEL_PATH="/autodl-fs/data/output/Variational-Posterior-Qwen3-VL-2B-smoke"
readonly FINAL_MIX_PATH="/autodl-fs/data/datasets/_smoke_variational_posterior_0.6b-GML-mix"
readonly FINAL_MODEL_PATH="/autodl-fs/data/output/Variational-Reasoning-Qwen3-VL-2B-GML-smoke"

# The original smoke wrapper hardcodes one seed/split through defaults.
readonly SEED="0"
readonly SPLIT_ID="0"
readonly MAX_SAMPLES="1"

# Posterior sampling GPU/runtime knobs. These match the full VLM script.
readonly POSTERIOR_SAMPLE_BACKEND="vllm"
readonly POSTERIOR_SAMPLE_ENFORCE_EAGER="0"
readonly POSTERIOR_SAMPLE_TENSOR_PARALLEL_SIZE="1"
readonly POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION="0.9"
readonly POSTERIOR_SAMPLE_MAX_TOKENS="4096"
readonly POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS="589824"
readonly POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS="1024"
readonly POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT='{"image": 1}'

# DeepSpeed/logp GPU knobs.
readonly INITIAL_LOGP_MASTER_PORT="29502"
readonly POSTERIOR_LOGP_MASTER_PORT="29503"
readonly LOGP_NUM_GPUS="1"

# Training distributed knobs.
readonly MASTER_ADDR="127.0.0.1"
readonly POSTERIOR_TRAIN_MASTER_PORT="29501"
readonly FINAL_TRAIN_MASTER_PORT="29504"
readonly SINGLE_GPU_DEEPSPEED_GLOO="0"

# Implementation scripts.
readonly CREATE_DATASET_SCRIPT="/root/VIAL/variational_reasoning/create_breakhis_full_dataset.py"
readonly POSTERIOR_TRAIN_CONFIG="/root/VIAL/LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml"
readonly FINAL_TRAIN_CONFIG="/root/VIAL/LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml"
readonly TRAIN_ENTRYPOINT="/root/VIAL/LLaMA-Factory/src/train.py"
readonly SAMPLE_POSTERIOR_SCRIPT="/root/VIAL/variational_reasoning/sample_from_variational_posterior.py"
readonly INITIAL_LOGP_SCRIPT="/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py"
readonly POSTERIOR_LOGP_SCRIPT="/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py"
readonly BUILD_GML_SCRIPT="/root/VIAL/variational_reasoning/build_data_GML.py"
readonly NORMALIZER_MODULE="variational_reasoning.data_process.compute_normalizer"

# Training knobs copied from the current VLM YAML/pipeline defaults.
readonly TRAIN_CUTOFF_LEN="4096"
readonly TRAIN_SAVE_TOTAL_LIMIT="1"
readonly TRAIN_REPORT_TO="none"
readonly TRAIN_PLOT_LOSS="true"
readonly POSTERIOR_TRAIN_RUN_NAME="Variational-Posterior-Qwen3-VL-2B-smoke"
readonly FINAL_TRAIN_RUN_NAME="Variational-Reasoning-Qwen3-VL-2B-GML-smoke"

# Derived dataset/artifact names.
readonly SMOKE_DATASET_NAME="$(basename "${SMOKE_DATASET_PATH}")"
readonly SMOKE_DATASET_DIR="$(dirname "${SMOKE_DATASET_PATH}")"
readonly POSTERIOR_MODEL_BASENAME="$(basename "${POSTERIOR_MODEL_PATH}")"
readonly POSTERIOR_SAMPLE_DIR="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${SEED}"
readonly INITIAL_LOGP_DIR="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${SPLIT_ID}-initial_logps"
readonly POSTERIOR_LOGP_DIR="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${SPLIT_ID}-posterior_logps"
readonly FINAL_MIX_NAME="$(basename "${FINAL_MIX_PATH}")"
readonly FINAL_MIX_DATASET_DIR="$(dirname "${FINAL_MIX_PATH}")"

# Cache and logging directories used by both environments.
export PATH="$(dirname "${LLAMA_FACTORY_PYTHON}"):${PATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export DISABLE_VERSION_CHECK="1"
export XDG_CACHE_HOME="${RUNTIME_CACHE_ROOT}"
export HF_HOME="${RUNTIME_CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export MPLCONFIGDIR="${RUNTIME_CACHE_ROOT}/matplotlib"
export TORCH_EXTENSIONS_DIR="${RUNTIME_CACHE_ROOT}/torch_extensions"
export TRITON_CACHE_DIR="${RUNTIME_CACHE_ROOT}/triton"
export WANDB_MODE="offline"
export WANDB_DIR="${AUTODL_OUTPUT_ROOT}/wandb"
export WANDB_CACHE_DIR="${RUNTIME_CACHE_ROOT}/wandb"
export WANDB_CONFIG_DIR="${RUNTIME_CACHE_ROOT}/wandb_config"

if [[ "${SINGLE_GPU_DEEPSPEED_GLOO}" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES="0"
  export NCCL_P2P_DISABLE="1"
  export NCCL_IB_DISABLE="1"
  export DEEPSPEED_DIST_BACKEND="gloo"
fi

require_executable() {
  local path="$1"
  if [[ ! -x "${path}" ]]; then
    echo "Missing executable: ${path}" >&2
    exit 1
  fi
}

require_path() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

has_model_dir() {
  local path="$1"
  [[ -f "${path}/config.json" ]] && ([[ -f "${path}/model.safetensors" ]] || compgen -G "${path}/*.safetensors" >/dev/null)
}

stage() {
  printf '\n[%s] %s\n' "$(date -Is)" "$1"
}

resolve_nproc_per_node() {
  if [[ "${SINGLE_GPU_DEEPSPEED_GLOO}" == "1" ]]; then
    printf '1\n'
    return
  fi

  "${LLAMA_FACTORY_PYTHON}" - <<'PY'
import torch
count = torch.cuda.device_count()
print(count if count > 0 else 1)
PY
}

compute_constant_loss_normalizer() {
  local dataset_path="$1"
  local label="$2"
  local output
  local value

  output="$(cd "${LLAMA_FACTORY_DIR}" && "${LLAMA_FACTORY_PYTHON}" -m "${NORMALIZER_MODULE}" \
    --dataset_path "${dataset_path}" \
    --base_model_name "${BASE_MODEL_PATH}" \
    --cutoff_len "${TRAIN_CUTOFF_LEN}")"
  printf '%s\n' "${output}" >&2

  value="$(printf '%s\n' "${output}" | awk -F': ' '/constant loss normalizer:/ {print $2}' | tail -n 1)"
  if [[ -z "${value}" ]]; then
    echo "Failed to parse constant loss normalizer for ${label}." >&2
    exit 1
  fi

  printf '%s\n' "${value}"
}

run_llamafactory_train() {
  local config_path="$1"
  local master_port="$2"
  shift 2

  local nproc_per_node
  nproc_per_node="$(resolve_nproc_per_node)"

  (
    cd "${LLAMA_FACTORY_DIR}"
    "${LLAMA_FACTORY_TORCHRUN}" \
      --nnodes 1 \
      --node_rank 0 \
      --nproc_per_node "${nproc_per_node}" \
      --master_addr "${MASTER_ADDR}" \
      --master_port "${master_port}" \
      "${TRAIN_ENTRYPOINT}" \
      "${config_path}" \
      "$@"
  )
}

# -----------------------------------------------------------------------------
# 1. Preflight checks and directories
# -----------------------------------------------------------------------------

require_executable "${LLAMA_FACTORY_PYTHON}"
require_executable "${LLAMA_FACTORY_TORCHRUN}"
require_executable "${LLAMA_FACTORY_DEEPSPEED}"
require_executable "${SKYTHOUGHT_PYTHON}"
require_path "${RAW_BREAKHIS_ROOT}" "raw BreaKHis root"
require_path "${BASE_MODEL_PATH}" "Qwen3-VL base model"
require_path "${TASK_CONFIG_PATH}" "BreaKHis task config"
require_path "${POSTERIOR_TRAIN_CONFIG}" "posterior training config"
require_path "${FINAL_TRAIN_CONFIG}" "final training config"
require_path "${TRAIN_ENTRYPOINT}" "LLaMA-Factory train entrypoint"

mkdir -p \
  "${AUTODL_DATA_ROOT}/datasets" \
  "${AUTODL_OUTPUT_ROOT}" \
  "${RUNTIME_CACHE_ROOT}" \
  "${ARTIFACT_ROOT}" \
  "${FINAL_MIX_DATASET_DIR}" \
  "${TORCH_EXTENSIONS_DIR}" \
  "${TRITON_CACHE_DIR}" \
  "${WANDB_DIR}" \
  "${WANDB_CACHE_DIR}" \
  "${WANDB_CONFIG_DIR}"

# -----------------------------------------------------------------------------
# 2. Create the 1-sample smoke dataset
# -----------------------------------------------------------------------------

stage "1/7 create 1-sample smoke dataset"
"${LLAMA_FACTORY_PYTHON}" "${CREATE_DATASET_SCRIPT}" \
  --raw_root "${RAW_BREAKHIS_ROOT}" \
  --output_dir "${SMOKE_DATASET_PATH}" \
  --task_config "${TASK_CONFIG_PATH}" \
  --max_samples "${MAX_SAMPLES}"

# -----------------------------------------------------------------------------
# 3. Train the variational posterior model
# -----------------------------------------------------------------------------

if has_model_dir "${POSTERIOR_MODEL_PATH}"; then
  stage "2/7 skip posterior training; model already exists"
  echo "posterior_model=${POSTERIOR_MODEL_PATH}"
else
  stage "2/7 train variational posterior model"
  posterior_normalizer="$(compute_constant_loss_normalizer "${SMOKE_DATASET_PATH}" "smoke posterior training dataset")"

  run_llamafactory_train "${POSTERIOR_TRAIN_CONFIG}" "${POSTERIOR_TRAIN_MASTER_PORT}" \
    "model_name_or_path=${BASE_MODEL_PATH}" \
    "dataset=${SMOKE_DATASET_NAME}" \
    "dataset_dir=${SMOKE_DATASET_DIR}" \
    "output_dir=${POSTERIOR_MODEL_PATH}" \
    "run_name=${POSTERIOR_TRAIN_RUN_NAME}" \
    "constant_loss_normalizer=${posterior_normalizer}" \
    "cutoff_len=${TRAIN_CUTOFF_LEN}" \
    "save_total_limit=${TRAIN_SAVE_TOTAL_LIMIT}" \
    "report_to=${TRAIN_REPORT_TO}" \
    "plot_loss=${TRAIN_PLOT_LOSS}"
fi

# -----------------------------------------------------------------------------
# 4. Sample posterior thought with the trained posterior model through vLLM
# -----------------------------------------------------------------------------

stage "3/7 sample posterior thought with vLLM"
posterior_sample_args=(
  --posterior_name "${POSTERIOR_MODEL_PATH}"
  --backend "${POSTERIOR_SAMPLE_BACKEND}"
  --dataset_path "${SMOKE_DATASET_PATH}"
  --seed "${SEED}"
  --tensor_parallel_size "${POSTERIOR_SAMPLE_TENSOR_PARALLEL_SIZE}"
  --gpu_memory_utilization "${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION}"
  --max_tokens "${POSTERIOR_SAMPLE_MAX_TOKENS}"
  --image_max_pixels "${POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS}"
  --image_min_pixels "${POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS}"
  --limit_mm_per_prompt "${POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT}"
  --max_samples "${MAX_SAMPLES}"
  --task_config "${TASK_CONFIG_PATH}"
  --output_dir "${POSTERIOR_SAMPLE_DIR}"
)

if [[ "${POSTERIOR_SAMPLE_ENFORCE_EAGER}" == "1" ]]; then
  posterior_sample_args+=(--enforce_eager)
fi

"${SKYTHOUGHT_PYTHON}" "${SAMPLE_POSTERIOR_SCRIPT}" "${posterior_sample_args[@]}"

# -----------------------------------------------------------------------------
# 5. Score the posterior sample with the initial model
# -----------------------------------------------------------------------------

stage "4/7 score posterior thought with initial model"
"${LLAMA_FACTORY_DEEPSPEED}" \
  --num_gpus "${LOGP_NUM_GPUS}" \
  --master_port "${INITIAL_LOGP_MASTER_PORT}" \
  "${INITIAL_LOGP_SCRIPT}" \
  --split_idx "${SPLIT_ID}" \
  --posterior_name "${POSTERIOR_MODEL_PATH}" \
  --initial_reasoning_model "${BASE_MODEL_PATH}" \
  --posterior_dataset_path "${POSTERIOR_SAMPLE_DIR}" \
  --max_samples "${MAX_SAMPLES}" \
  --task_config "${TASK_CONFIG_PATH}" \
  --think_prompt_style "final" \
  --think_use_hint "false" \
  --output_dir "${INITIAL_LOGP_DIR}"

# -----------------------------------------------------------------------------
# 6. Score the posterior sample with the posterior model
# -----------------------------------------------------------------------------

stage "5/7 score posterior thought with posterior model"
"${LLAMA_FACTORY_DEEPSPEED}" \
  --num_gpus "${LOGP_NUM_GPUS}" \
  --master_port "${POSTERIOR_LOGP_MASTER_PORT}" \
  "${POSTERIOR_LOGP_SCRIPT}" \
  --split_idx "${SPLIT_ID}" \
  --posterior_name "${POSTERIOR_MODEL_PATH}" \
  --posterior_dataset_path "${POSTERIOR_SAMPLE_DIR}" \
  --max_samples "${MAX_SAMPLES}" \
  --task_config "${TASK_CONFIG_PATH}" \
  --output_dir "${POSTERIOR_LOGP_DIR}"

# -----------------------------------------------------------------------------
# 7. Build the final 1-sample GML mix dataset
# -----------------------------------------------------------------------------

stage "6/7 build GML mix dataset"
"${LLAMA_FACTORY_PYTHON}" "${BUILD_GML_SCRIPT}" \
  --posterior_name "${POSTERIOR_MODEL_PATH}" \
  --artifacts_root "${ARTIFACT_ROOT}" \
  --bespoke_dataset_path "${SMOKE_DATASET_PATH}" \
  --split_ids "${SPLIT_ID}" \
  --max_samples "${MAX_SAMPLES}" \
  --task_config "${TASK_CONFIG_PATH}" \
  --output_dir "${FINAL_MIX_PATH}"

# -----------------------------------------------------------------------------
# 8. Train the final reasoning model on the GML mix
# -----------------------------------------------------------------------------

if has_model_dir "${FINAL_MODEL_PATH}"; then
  stage "7/7 skip final training; model already exists"
  echo "final_model=${FINAL_MODEL_PATH}"
else
  stage "7/7 train final GML reasoning model"
  final_normalizer="$(compute_constant_loss_normalizer "${FINAL_MIX_PATH}" "smoke final GML dataset")"

  run_llamafactory_train "${FINAL_TRAIN_CONFIG}" "${FINAL_TRAIN_MASTER_PORT}" \
    "model_name_or_path=${BASE_MODEL_PATH}" \
    "dataset=${FINAL_MIX_NAME}" \
    "dataset_dir=${FINAL_MIX_DATASET_DIR}" \
    "output_dir=${FINAL_MODEL_PATH}" \
    "run_name=${FINAL_TRAIN_RUN_NAME}" \
    "constant_loss_normalizer=${final_normalizer}" \
    "cutoff_len=${TRAIN_CUTOFF_LEN}" \
    "save_total_limit=${TRAIN_SAVE_TOTAL_LIMIT}" \
    "report_to=${TRAIN_REPORT_TO}" \
    "plot_loss=${TRAIN_PLOT_LOSS}"
fi

cat <<EOF

Smoke training run finished.
smoke_dataset=${SMOKE_DATASET_PATH}
posterior_model=${POSTERIOR_MODEL_PATH}
posterior_samples=${POSTERIOR_SAMPLE_DIR}
initial_logps=${INITIAL_LOGP_DIR}
posterior_logps=${POSTERIOR_LOGP_DIR}
final_mix=${FINAL_MIX_PATH}
final_model=${FINAL_MODEL_PATH}
EOF
