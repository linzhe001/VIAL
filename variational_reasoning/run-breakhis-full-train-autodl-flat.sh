#!/usr/bin/env bash

set -euo pipefail

# Fully flattened, hardcoded BreaKHis/Qwen3-VL full run.
#
# This is the full-data sibling of:
#   variational_reasoning/run-breakhis-single-sample-smoke-autodl-flat.sh
#
# It is intentionally written as a linear script so the full workflow can be read
# without jumping through these generic wrappers:
#   run-breakhis-full-train-autodl.sh
#   run-local-0.6b-gml-pipeline.sh
#   run_vllm_posterior_batch.sh
#   launch-local-0.6b-estimate-*.sh
#   LLaMA-Factory/variational_reasoning/train/*/launch-local-0.6b.sh
#
# Compared with the smoke flat script, this full script changes only the parts
# that must change for a full run:
#   - use the full BreaKHis posterior dataset instead of the 1-sample smoke set
#   - train the posterior model before sampling
#   - sample four posterior splits/seeds: 0 1 2 3
#   - score four posterior splits: 0 1 2 3
#   - train the final GML model after building the GML mix
#   - expose the GPU/process knobs as fixed constants near the top
#
# Important: this script follows the current VLM/Qwen3-VL path. The old LLM 4096
# scripts are useful only for high-level stage ordering; their text-only dataset,
# prompt, model, and environment assumptions are not copied here.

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
readonly BASE_MODEL_PATH="/root/VIAL/models/Qwen3-VL-2B-Thinking"
readonly TASK_CONFIG_PATH="/root/VIAL/variational_reasoning/breakhis_task_config.yaml"
readonly DATASET_ROOT="/autodl-fs/data/datasets"
# Step 4-5: sample thinking traces from the initial base model.
readonly INITIAL_SAMPLE_M="8"
readonly INITIAL_SAMPLE_SCRIPT="/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model_vlm.py"

# Step 6: build the weighted posterior dataset from initial traces.
readonly BUILD_WEIGHTED_POSTERIOR_SCRIPT="/root/VIAL/variational_reasoning/build_data_weighted_posterior.py"
readonly WEIGHTED_POSTERIOR_DATASET_NAME="breakhis_weighted_posterior"
readonly WEIGHTED_POSTERIOR_DATASET_PATH="${DATASET_ROOT}/${WEIGHTED_POSTERIOR_DATASET_NAME}"

# The static posterior dataset is still needed as the base for initial sampling.
readonly STATIC_DATASET_NAME="breakhis_variational_posterior"
readonly STATIC_DATASET_PATH="${DATASET_ROOT}/${STATIC_DATASET_NAME}"

# Training dataset for the posterior model — now points to the weighted dataset.
readonly TRAIN_DATASET_NAME="${WEIGHTED_POSTERIOR_DATASET_NAME}"
readonly TRAIN_DATASET_PATH="${WEIGHTED_POSTERIOR_DATASET_PATH}"
readonly GML_DATASET_INPUT_PATH="${STATIC_DATASET_PATH}"

# Output layout.
readonly AUTODL_DATA_ROOT="/autodl-fs/data"
readonly AUTODL_OUTPUT_ROOT="/autodl-fs/data/output"
readonly RUNTIME_CACHE_ROOT="/autodl-fs/data/output/.cache"
readonly ARTIFACT_ROOT="/autodl-fs/data/output/artifacts/variational_reasoning_full"
readonly POSTERIOR_MODEL_PATH="/autodl-fs/data/output/Variational-Posterior-Qwen3-VL-2B"
readonly FINAL_MIX_PATH="/autodl-fs/data/output/datasets/breakhis_variational_gml_mix"
readonly FINAL_MODEL_PATH="/autodl-fs/data/output/Variational-Reasoning-Qwen3-VL-2B-GML"

# Optional screen launcher. Normal runs stay in the foreground; use
# START_IN_SCREEN=1 to detach this same full script into a screen session.
if [[ "${START_IN_SCREEN:-0}" == "1" && -z "${STY:-}" ]]; then
  screen_session_name="${SCREEN_SESSION_NAME:-breakhis_full_train}"
  screen_log_dir="${SCREEN_LOG_DIR:-${AUTODL_OUTPUT_ROOT}/logs}"
  screen_log_file="${SCREEN_LOG_FILE:-${screen_log_dir}/breakhis_full_train_$(date +%Y%m%d_%H%M%S).log}"
  screen_shutdown_after_success="${SHUTDOWN_AFTER_SUCCESS:-0}"

  if ! command -v screen >/dev/null 2>&1; then
    echo "screen is not installed or not in PATH." >&2
    exit 1
  fi

  if screen -list | grep -q "[.]${screen_session_name}[[:space:]]"; then
    echo "screen session already exists: ${screen_session_name}" >&2
    echo "Attach with: screen -r ${screen_session_name}" >&2
    exit 1
  fi

  mkdir -p "${screen_log_dir}"
  {
    echo "Started at: $(date -Is)"
    echo "session=${screen_session_name}"
    echo "shutdown_after_success=${screen_shutdown_after_success}"
  } > "${screen_log_file}"

  screen -S "${screen_session_name}" -dm bash -lc "cd '${ROOT_DIR}' && START_IN_SCREEN=0 SHUTDOWN_AFTER_SUCCESS='${screen_shutdown_after_success}' bash '${ROOT_DIR}/variational_reasoning/run-breakhis-full-train-autodl-flat.sh' 2>&1 | tee -a '${screen_log_file}'"

  echo "Started screen session: ${screen_session_name}"
  echo "Attach: screen -r ${screen_session_name}"
  echo "Detach: Ctrl-a d"
  echo "Log: ${screen_log_file}"
  exit 0
fi

# Seeds/splits. Each seed produces one posterior sample dataset, and the same
# numeric ids are used later for initial/posterior logp scoring.
readonly SEEDS="0 1 2 3"
readonly SPLIT_IDS="0 1 2 3"
readonly EXPECTED_FULL_SPLITS="4"

# Posterior sampling GPU/runtime knobs. These match the current VLM defaults.
readonly POSTERIOR_SAMPLE_BACKEND="vllm"
readonly POSTERIOR_SAMPLE_ENFORCE_EAGER="0"
readonly POSTERIOR_SAMPLE_TENSOR_PARALLEL_SIZE="1"
readonly POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION="0.9"
readonly POSTERIOR_SAMPLE_MAX_TOKENS="4096"
readonly POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS="589824"
readonly POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS="1024"
readonly POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT='{"image": 1}'

# Initial model sampling GPU knobs (Steps 4-5).
readonly INITIAL_SAMPLE_BACKEND="vllm"
readonly INITIAL_SAMPLE_ENFORCE_EAGER="0"
readonly INITIAL_SAMPLE_TENSOR_PARALLEL_SIZE="1"
readonly INITIAL_SAMPLE_GPU_MEMORY_UTILIZATION="0.9"
readonly INITIAL_SAMPLE_MAX_TOKENS="4096"
readonly INITIAL_SAMPLE_IMAGE_MAX_PIXELS="589824"
readonly INITIAL_SAMPLE_IMAGE_MIN_PIXELS="1024"
readonly INITIAL_SAMPLE_LIMIT_MM_PER_PROMPT='{"image": 1}'
readonly INITIAL_SAMPLE_TEMPERATURE="0.7"
readonly INITIAL_SAMPLE_SEED="42"

# DeepSpeed/logp GPU knobs.
readonly INITIAL_LOGP_MASTER_PORT="29502"
readonly POSTERIOR_LOGP_MASTER_PORT="29503"
readonly LOGP_NUM_GPUS="1"

# Training distributed knobs. Set SINGLE_GPU_DEEPSPEED_GLOO=1 in the old 4096
# wrapper only for single-GPU debugging; the full VLM path defaults to all visible
# GPUs through torchrun.
readonly MASTER_ADDR="127.0.0.1"
readonly POSTERIOR_TRAIN_MASTER_PORT="29501"
readonly FINAL_TRAIN_MASTER_PORT="29504"
readonly SINGLE_GPU_DEEPSPEED_GLOO="0"

# LLaMA-Factory training configs and direct implementation scripts.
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
readonly POSTERIOR_TRAIN_RUN_NAME="Variational-Posterior-Qwen3-VL-2B"
readonly FINAL_TRAIN_RUN_NAME="Variational-Reasoning-Qwen3-VL-2B-GML"

# Derived artifact names.
readonly POSTERIOR_MODEL_BASENAME="$(basename "${POSTERIOR_MODEL_PATH}")"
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

count_words() {
  local raw="$1"
  local count=0
  local item
  for item in ${raw}; do
    count=$((count + 1))
  done
  printf '%s\n' "${count}"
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
require_path "${BASE_MODEL_PATH}" "Qwen3-VL base model"
require_path "${TASK_CONFIG_PATH}" "BreaKHis task config"
require_path "${STATIC_DATASET_PATH}" "full BreaKHis posterior dataset"
require_path "${GML_DATASET_INPUT_PATH}" "GML input dataset"
require_path "${POSTERIOR_TRAIN_CONFIG}" "posterior training config"
require_path "${FINAL_TRAIN_CONFIG}" "final training config"
require_path "${TRAIN_ENTRYPOINT}" "LLaMA-Factory train entrypoint"
require_path "${INITIAL_SAMPLE_SCRIPT}" "initial sample script"
require_path "${BUILD_WEIGHTED_POSTERIOR_SCRIPT}" "weighted posterior builder script"

if [[ "$(count_words "${SEEDS}")" != "${EXPECTED_FULL_SPLITS}" ]]; then
  echo "Expected ${EXPECTED_FULL_SPLITS} seeds, got: ${SEEDS}" >&2
  exit 1
fi
if [[ "$(count_words "${SPLIT_IDS}")" != "${EXPECTED_FULL_SPLITS}" ]]; then
  echo "Expected ${EXPECTED_FULL_SPLITS} split ids, got: ${SPLIT_IDS}" >&2
  exit 1
fi

mkdir -p \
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
# 2. Sample M thinking traces from the initial (base) model  [Steps 4-5]
# -----------------------------------------------------------------------------

readonly INITIAL_SAMPLES_PATH="${ARTIFACT_ROOT}/initial_samples-$(basename "${BASE_MODEL_PATH}")"

if [[ -d "${INITIAL_SAMPLES_PATH}" ]]; then
  stage "2/9 skip initial model sampling; traces already exist"
  echo "initial_samples=${INITIAL_SAMPLES_PATH}"
else
  stage "2/9 sample ${INITIAL_SAMPLE_M} thinking traces from base model (Steps 4-5)"

  initial_sample_args=(
    --model_name_or_path "${BASE_MODEL_PATH}"
    --dataset_path "${STATIC_DATASET_PATH}"
    --num_samples "${INITIAL_SAMPLE_M}"
    --backend "${INITIAL_SAMPLE_BACKEND}"
    --tensor_parallel_size "${INITIAL_SAMPLE_TENSOR_PARALLEL_SIZE}"
    --gpu_memory_utilization "${INITIAL_SAMPLE_GPU_MEMORY_UTILIZATION}"
    --max_tokens "${INITIAL_SAMPLE_MAX_TOKENS}"
    --temperature "${INITIAL_SAMPLE_TEMPERATURE}"
    --image_max_pixels "${INITIAL_SAMPLE_IMAGE_MAX_PIXELS}"
    --image_min_pixels "${INITIAL_SAMPLE_IMAGE_MIN_PIXELS}"
    --limit_mm_per_prompt "${INITIAL_SAMPLE_LIMIT_MM_PER_PROMPT}"
    --task_config "${TASK_CONFIG_PATH}"
    --seed "${INITIAL_SAMPLE_SEED}"
    --output_dir "${INITIAL_SAMPLES_PATH}"
  )

  if [[ "${INITIAL_SAMPLE_ENFORCE_EAGER}" == "1" ]]; then
    initial_sample_args+=(--enforce_eager)
  fi

  "${SKYTHOUGHT_PYTHON}" "${INITIAL_SAMPLE_SCRIPT}" "${initial_sample_args[@]}"
  echo "[done] initial model sampling"
fi

# -----------------------------------------------------------------------------
# 3. Build the weighted posterior dataset  [Step 6a]
# -----------------------------------------------------------------------------

if [[ -d "${WEIGHTED_POSTERIOR_DATASET_PATH}" ]]; then
  stage "3/9 skip weighted posterior dataset build; already exists"
  echo "weighted_posterior=${WEIGHTED_POSTERIOR_DATASET_PATH}"
else
  stage "3/9 build weighted posterior dataset (Step 6a)"

  "${LLAMA_FACTORY_PYTHON}" "${BUILD_WEIGHTED_POSTERIOR_SCRIPT}" \
    --samples_path "${INITIAL_SAMPLES_PATH}" \
    --task_config "${TASK_CONFIG_PATH}" \
    --output_dir "${WEIGHTED_POSTERIOR_DATASET_PATH}"

  echo "[done] weighted posterior dataset"
fi

# -----------------------------------------------------------------------------
# 4. Train the variational posterior model on weighted data  [Step 6b]
# -----------------------------------------------------------------------------

if has_model_dir "${POSTERIOR_MODEL_PATH}"; then
  stage "4/9 skip posterior training; model already exists"
  echo "posterior_model=${POSTERIOR_MODEL_PATH}"
else
  stage "4/9 train variational posterior model on weighted data"

  posterior_normalizer="$(compute_constant_loss_normalizer "${WEIGHTED_POSTERIOR_DATASET_PATH}" "weighted posterior dataset")"

  run_llamafactory_train "${POSTERIOR_TRAIN_CONFIG}" "${POSTERIOR_TRAIN_MASTER_PORT}" \
    "model_name_or_path=${BASE_MODEL_PATH}" \
    "dataset=${WEIGHTED_POSTERIOR_DATASET_NAME}" \
    "dataset_dir=${DATASET_ROOT}" \
    "output_dir=${POSTERIOR_MODEL_PATH}" \
    "run_name=${POSTERIOR_TRAIN_RUN_NAME}" \
    "constant_loss_normalizer=${posterior_normalizer}" \
    "cutoff_len=${TRAIN_CUTOFF_LEN}" \
    "save_total_limit=${TRAIN_SAVE_TOTAL_LIMIT}" \
    "report_to=${TRAIN_REPORT_TO}" \
    "plot_loss=${TRAIN_PLOT_LOSS}"
fi

# -----------------------------------------------------------------------------
# 5. Sample posterior thoughts for four seeds
# -----------------------------------------------------------------------------

stage "5/9 sample posterior thoughts with vLLM"
for seed in ${SEEDS}; do
  posterior_sample_dir="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${seed}"
  echo "[run] seed=${seed} output=${posterior_sample_dir}"

  posterior_sample_args=(
    --posterior_name "${POSTERIOR_MODEL_PATH}"
    --backend "${POSTERIOR_SAMPLE_BACKEND}"
    --dataset_path "${TRAIN_DATASET_PATH}"
    --seed "${seed}"
    --tensor_parallel_size "${POSTERIOR_SAMPLE_TENSOR_PARALLEL_SIZE}"
    --gpu_memory_utilization "${POSTERIOR_SAMPLE_GPU_MEMORY_UTILIZATION}"
    --max_tokens "${POSTERIOR_SAMPLE_MAX_TOKENS}"
    --image_max_pixels "${POSTERIOR_SAMPLE_IMAGE_MAX_PIXELS}"
    --image_min_pixels "${POSTERIOR_SAMPLE_IMAGE_MIN_PIXELS}"
    --limit_mm_per_prompt "${POSTERIOR_SAMPLE_LIMIT_MM_PER_PROMPT}"
    --task_config "${TASK_CONFIG_PATH}"
    --output_dir "${posterior_sample_dir}"
  )

  if [[ "${POSTERIOR_SAMPLE_ENFORCE_EAGER}" == "1" ]]; then
    posterior_sample_args+=(--enforce_eager)
  fi

  "${SKYTHOUGHT_PYTHON}" "${SAMPLE_POSTERIOR_SCRIPT}" "${posterior_sample_args[@]}"
  echo "[done] seed=${seed}"
done

# -----------------------------------------------------------------------------
# 6. Score each posterior split with the initial model
# -----------------------------------------------------------------------------

stage "6/9 score posterior thoughts with initial model"
for split_id in ${SPLIT_IDS}; do
  posterior_sample_dir="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${split_id}"
  initial_logp_dir="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${split_id}-initial_logps"
  echo "[run] initial logp split=${split_id} output=${initial_logp_dir}"

  "${LLAMA_FACTORY_DEEPSPEED}" \
    --num_gpus "${LOGP_NUM_GPUS}" \
    --master_port "${INITIAL_LOGP_MASTER_PORT}" \
    "${INITIAL_LOGP_SCRIPT}" \
    --split_idx "${split_id}" \
    --posterior_name "${POSTERIOR_MODEL_PATH}" \
    --initial_reasoning_model "${BASE_MODEL_PATH}" \
    --posterior_dataset_path "${posterior_sample_dir}" \
    --task_config "${TASK_CONFIG_PATH}" \
    --think_prompt_style "final" \
    --think_use_hint "false" \
    --output_dir "${initial_logp_dir}"

  echo "[done] initial logp split=${split_id}"
done
# -----------------------------------------------------------------------------
# 7. Score each posterior split with the posterior model
# -----------------------------------------------------------------------------

stage "7/9 score posterior thoughts with posterior model"
for split_id in ${SPLIT_IDS}; do
  posterior_sample_dir="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${split_id}"
  posterior_logp_dir="${ARTIFACT_ROOT}/${POSTERIOR_MODEL_BASENAME}-${split_id}-posterior_logps"
  echo "[run] posterior logp split=${split_id} output=${posterior_logp_dir}"

  "${LLAMA_FACTORY_DEEPSPEED}" \
    --num_gpus "${LOGP_NUM_GPUS}" \
    --master_port "${POSTERIOR_LOGP_MASTER_PORT}" \
    "${POSTERIOR_LOGP_SCRIPT}" \
    --split_idx "${split_id}" \
    --posterior_name "${POSTERIOR_MODEL_PATH}" \
    --posterior_dataset_path "${posterior_sample_dir}" \
    --task_config "${TASK_CONFIG_PATH}" \
    --output_dir "${posterior_logp_dir}"

  echo "[done] posterior logp split=${split_id}"
done

# -----------------------------------------------------------------------------
# 8. Build the GML mix dataset from posterior samples and logp scores
# -----------------------------------------------------------------------------

stage "8/9 build full GML mix dataset"
"${LLAMA_FACTORY_PYTHON}" "${BUILD_GML_SCRIPT}" \
  --posterior_name "${POSTERIOR_MODEL_PATH}" \
  --artifacts_root "${ARTIFACT_ROOT}" \
  --bespoke_dataset_path "${GML_DATASET_INPUT_PATH}" \
  --split_ids "${SPLIT_IDS}" \
  --task_config "${TASK_CONFIG_PATH}" \
  --output_dir "${FINAL_MIX_PATH}"

# -----------------------------------------------------------------------------
# 9. Train the final reasoning model on the GML mix
# -----------------------------------------------------------------------------

if has_model_dir "${FINAL_MODEL_PATH}"; then
  stage "9/9 skip final training; model already exists"
  echo "final_model=${FINAL_MODEL_PATH}"
else
  stage "9/9 train final GML reasoning model"
  final_normalizer="$(compute_constant_loss_normalizer "${FINAL_MIX_PATH}" "final GML dataset")"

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

Full BreaKHis/Qwen3-VL run finished.
train_dataset=${TRAIN_DATASET_PATH}
posterior_model=${POSTERIOR_MODEL_PATH}
artifacts_root=${ARTIFACT_ROOT}
final_mix=${FINAL_MIX_PATH}
final_model=${FINAL_MODEL_PATH}
shutdown_after_success=${SHUTDOWN_AFTER_SUCCESS:-1}
EOF

if [[ "${SHUTDOWN_AFTER_SUCCESS:-1}" == "1" ]]; then
  stage "shutdown after successful full run"
  shutdown -h now
fi
