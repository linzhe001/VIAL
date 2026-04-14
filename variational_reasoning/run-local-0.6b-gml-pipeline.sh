#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

resolve_required_executable() {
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
LLAMA_FACTORY_DIR="${ROOT_DIR}/LLaMA-Factory"
LLAMA_FACTORY_PYTHON="$(resolve_required_executable "${LLAMA_FACTORY_PYTHON:-}" "/root/miniconda3/envs/llama_factory/bin/python")"
LLAMA_FACTORY_TORCHRUN="$(resolve_required_executable "${LLAMA_FACTORY_TORCHRUN:-}" "/root/miniconda3/envs/llama_factory/bin/torchrun")"
LLAMA_FACTORY_DEEPSPEED="$(resolve_required_executable "${LLAMA_FACTORY_DEEPSPEED:-}" "/root/miniconda3/envs/llama_factory/bin/deepspeed")"
SKYTHOUGHT_PYTHON="$(resolve_required_executable "${SKYTHOUGHT_PYTHON:-}" "${LLAMA_FACTORY_PYTHON}" "/root/miniconda3/envs/skythought/bin/python")"
AUTODL_DATA_ROOT="${AUTODL_DATA_ROOT:-/root/autodl-fs}"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-${AUTODL_DATA_ROOT}/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"

export LLAMA_FACTORY_PYTHON
export LLAMA_FACTORY_TORCHRUN
export LLAMA_FACTORY_DEEPSPEED
export SKYTHOUGHT_PYTHON

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${RUNTIME_CACHE_ROOT}}"
export HF_HOME="${HF_HOME:-${RUNTIME_CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RUNTIME_CACHE_ROOT}/matplotlib}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${RUNTIME_CACHE_ROOT}/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${RUNTIME_CACHE_ROOT}/triton}"

INITIAL_TRAIN_SCRIPT="${ROOT_DIR}/LLaMA-Factory/variational_reasoning/train/train_initial_reasoning_model/launch-local-0.6b.sh"
POSTERIOR_TRAIN_SCRIPT="${ROOT_DIR}/LLaMA-Factory/variational_reasoning/train/train_variational_posterior/launch-local-0.6b.sh"
FINAL_TRAIN_SCRIPT="${ROOT_DIR}/LLaMA-Factory/variational_reasoning/train/train_final_reasoning_model/launch-local-0.6b.sh"
POSTERIOR_SAMPLE_SCRIPT="${ROOT_DIR}/variational_reasoning/run_vllm_posterior_batch.sh"
INITIAL_LOGP_SCRIPT="${ROOT_DIR}/variational_reasoning/launch-local-0.6b-estimate-initial-logp.sh"
POSTERIOR_LOGP_SCRIPT="${ROOT_DIR}/variational_reasoning/launch-local-0.6b-estimate-posterior-logp.sh"
BUILD_GML_SCRIPT="${ROOT_DIR}/variational_reasoning/build_data_GML.py"

SMOKE_MODE="${SMOKE_MODE:-0}"
FAST_MODE="${FAST_MODE:-0}"
STATUS_ONLY="${STATUS_ONLY:-0}"

DEFAULT_INITIAL_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B"
DEFAULT_POSTERIOR_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B"
DEFAULT_FINAL_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/Variational-Reasoning-0.6B-GML"
DEFAULT_FINAL_MIX_PATH="${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B-GML-mix"
DEFAULT_ARTIFACT_ROOT="${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning"
DEFAULT_SEEDS="0 1 2 3"

if [[ "${SMOKE_MODE}" == "1" ]]; then
  DEFAULT_INITIAL_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/_smoke_initial_reasoning_0.6b"
  DEFAULT_POSTERIOR_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/_smoke_variational_posterior_0.6b"
  DEFAULT_FINAL_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/_smoke_variational_reasoning_0.6b_gml"
  DEFAULT_FINAL_MIX_PATH="${AUTODL_OUTPUT_ROOT}/_smoke_variational_posterior_0.6b-GML-mix"
  DEFAULT_ARTIFACT_ROOT="${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning_smoke"
  DEFAULT_SEEDS="0"
elif [[ "${FAST_MODE}" == "1" ]]; then
  DEFAULT_INITIAL_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B-4096"
  DEFAULT_POSTERIOR_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B-4096"
  DEFAULT_FINAL_MODEL_PATH="${AUTODL_OUTPUT_ROOT}/Variational-Reasoning-0.6B-GML-4096"
  DEFAULT_FINAL_MIX_PATH="${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B-GML-mix-4096"
  DEFAULT_ARTIFACT_ROOT="${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning_4096"
fi

BASE_MODEL_PATH="${BASE_MODEL_PATH:-${ROOT_DIR}/models/Qwen3-0.6B}"
INITIAL_TRAIN_DATASET_NAME="${INITIAL_TRAIN_DATASET_NAME:-Bespoke-Stratos-17k-Reasoning-4096}"
INITIAL_TRAIN_DATASET_PATH="${INITIAL_TRAIN_DATASET_PATH:-${AUTODL_DATA_ROOT}/${INITIAL_TRAIN_DATASET_NAME}/data/train-00000-of-00001.parquet}"
POSTERIOR_TRAIN_DATASET_NAME="${POSTERIOR_TRAIN_DATASET_NAME:-Bespoke-Stratos-17k-Train-Posterior-PB-4096}"
POSTERIOR_TRAIN_DATASET_PATH="${POSTERIOR_TRAIN_DATASET_PATH:-${AUTODL_DATA_ROOT}/${POSTERIOR_TRAIN_DATASET_NAME}/data/train-00000-of-00001.parquet}"
POSTERIOR_SAMPLE_DATASET_PATH="${POSTERIOR_SAMPLE_DATASET_PATH:-$(dirname "$(dirname "${POSTERIOR_TRAIN_DATASET_PATH}")")}"
INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH:-${DEFAULT_INITIAL_MODEL_PATH}}"
POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH:-${DEFAULT_POSTERIOR_MODEL_PATH}}"
FINAL_MODEL_PATH="${FINAL_MODEL_PATH:-${DEFAULT_FINAL_MODEL_PATH}}"
FINAL_MIX_PATH="${FINAL_MIX_PATH:-${DEFAULT_FINAL_MIX_PATH}}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${DEFAULT_ARTIFACT_ROOT}}"
BESPOKE_REFORMATTED_PATH="${BESPOKE_REFORMATTED_PATH:-${AUTODL_DATA_ROOT}/Bespoke-Stratos-17k-Reformatted-4096}"
BESPOKE_REFORMATTED_NAME="${BESPOKE_REFORMATTED_NAME:-zhouxiangxin/Bespoke-Stratos-17k-Reformatted}"
SEEDS="${SEEDS:-${DEFAULT_SEEDS}}"
SPLIT_IDS="${SPLIT_IDS:-${SEEDS}}"
NUM_SPLITS="${NUM_SPLITS:-}"

TRAIN_DEEPSPEED_CONFIG="${TRAIN_DEEPSPEED_CONFIG:-}"
INITIAL_MASTER_PORT="${INITIAL_MASTER_PORT:-29500}"
POSTERIOR_MASTER_PORT="${POSTERIOR_MASTER_PORT:-29501}"
INITIAL_LOGP_MASTER_PORT="${INITIAL_LOGP_MASTER_PORT:-29502}"
POSTERIOR_LOGP_MASTER_PORT="${POSTERIOR_LOGP_MASTER_PORT:-29503}"
FINAL_MASTER_PORT="${FINAL_MASTER_PORT:-29504}"
EXPECTED_FULL_SPLITS="${EXPECTED_FULL_SPLITS:-4}"
DEFAULT_FAST_SAMPLES="${DEFAULT_FAST_SAMPLES:-4096}"
TRAIN_SAVE_TOTAL_LIMIT="${TRAIN_SAVE_TOTAL_LIMIT:-1}"

if [[ "${SMOKE_MODE}" == "1" ]]; then
  RUN_INITIAL_TRAIN="${RUN_INITIAL_TRAIN:-0}"
  RUN_POSTERIOR_TRAIN="${RUN_POSTERIOR_TRAIN:-0}"
  RUN_POSTERIOR_SAMPLE="${RUN_POSTERIOR_SAMPLE:-1}"
  RUN_INITIAL_LOGP="${RUN_INITIAL_LOGP:-1}"
  RUN_POSTERIOR_LOGP="${RUN_POSTERIOR_LOGP:-1}"
  RUN_BUILD_GML="${RUN_BUILD_GML:-1}"
  RUN_FINAL_TRAIN="${RUN_FINAL_TRAIN:-0}"
  MAX_SAMPLES="${MAX_SAMPLES:-1}"
  POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-transformers}"
  TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-1}"
  TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-1}"
  TRAIN_NUM_EPOCHS="${TRAIN_NUM_EPOCHS:-1.0}"
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-1}"
  TRAIN_LOGGING_STEPS="${TRAIN_LOGGING_STEPS:-1}"
  TRAIN_CUTOFF_LEN="${TRAIN_CUTOFF_LEN:-4096}"
  TRAIN_OVERWRITE_OUTPUT_DIR="${TRAIN_OVERWRITE_OUTPUT_DIR:-true}"
  TRAIN_REPORT_TO="${TRAIN_REPORT_TO:-none}"
  TRAIN_PLOT_LOSS="${TRAIN_PLOT_LOSS:-false}"
elif [[ "${FAST_MODE}" == "1" ]]; then
  RUN_INITIAL_TRAIN="${RUN_INITIAL_TRAIN:-1}"
  RUN_POSTERIOR_TRAIN="${RUN_POSTERIOR_TRAIN:-1}"
  RUN_POSTERIOR_SAMPLE="${RUN_POSTERIOR_SAMPLE:-1}"
  RUN_INITIAL_LOGP="${RUN_INITIAL_LOGP:-1}"
  RUN_POSTERIOR_LOGP="${RUN_POSTERIOR_LOGP:-1}"
  RUN_BUILD_GML="${RUN_BUILD_GML:-1}"
  RUN_FINAL_TRAIN="${RUN_FINAL_TRAIN:-1}"
  MAX_SAMPLES="${MAX_SAMPLES:-${DEFAULT_FAST_SAMPLES}}"
  POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-auto}"
  TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-${DEFAULT_FAST_SAMPLES}}"
  FINAL_TRAIN_MAX_SAMPLES="${FINAL_TRAIN_MAX_SAMPLES:-}"
  TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-}"
  TRAIN_NUM_EPOCHS="${TRAIN_NUM_EPOCHS:-1.0}"
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500}"
  TRAIN_LOGGING_STEPS="${TRAIN_LOGGING_STEPS:-10}"
  TRAIN_CUTOFF_LEN="${TRAIN_CUTOFF_LEN:-4096}"
  TRAIN_OVERWRITE_OUTPUT_DIR="${TRAIN_OVERWRITE_OUTPUT_DIR:-}"
  TRAIN_REPORT_TO="${TRAIN_REPORT_TO:-}"
  TRAIN_PLOT_LOSS="${TRAIN_PLOT_LOSS:-}"
else
  RUN_INITIAL_TRAIN="${RUN_INITIAL_TRAIN:-1}"
  RUN_POSTERIOR_TRAIN="${RUN_POSTERIOR_TRAIN:-1}"
  RUN_POSTERIOR_SAMPLE="${RUN_POSTERIOR_SAMPLE:-1}"
  RUN_INITIAL_LOGP="${RUN_INITIAL_LOGP:-1}"
  RUN_POSTERIOR_LOGP="${RUN_POSTERIOR_LOGP:-1}"
  RUN_BUILD_GML="${RUN_BUILD_GML:-1}"
  RUN_FINAL_TRAIN="${RUN_FINAL_TRAIN:-1}"
  MAX_SAMPLES="${MAX_SAMPLES:-}"
  POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND:-auto}"
  TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-}"
  FINAL_TRAIN_MAX_SAMPLES="${FINAL_TRAIN_MAX_SAMPLES:-}"
  TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-}"
  TRAIN_NUM_EPOCHS="${TRAIN_NUM_EPOCHS:-}"
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-}"
  TRAIN_LOGGING_STEPS="${TRAIN_LOGGING_STEPS:-}"
  TRAIN_CUTOFF_LEN="${TRAIN_CUTOFF_LEN:-4096}"
  TRAIN_OVERWRITE_OUTPUT_DIR="${TRAIN_OVERWRITE_OUTPUT_DIR:-}"
  TRAIN_REPORT_TO="${TRAIN_REPORT_TO:-}"
  TRAIN_PLOT_LOSS="${TRAIN_PLOT_LOSS:-}"
fi


if [[ "${POSTERIOR_SAMPLE_BACKEND}" == "vllm" ]]; then
  if ! "${SKYTHOUGHT_PYTHON}" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("vllm") else 1)' >/dev/null 2>&1; then
    printf '[warn] vllm is not installed in %s; falling back to POSTERIOR_SAMPLE_BACKEND=auto\n' "${SKYTHOUGHT_PYTHON}" >&2
    POSTERIOR_SAMPLE_BACKEND="auto"
  fi
fi
FORCE_TRAIN="${FORCE_TRAIN:-0}"
INITIAL_RUN_NAME="${INITIAL_RUN_NAME:-$(basename "${INITIAL_MODEL_PATH}")}"
POSTERIOR_RUN_NAME="${POSTERIOR_RUN_NAME:-$(basename "${POSTERIOR_MODEL_PATH}")}"
FINAL_RUN_NAME="${FINAL_RUN_NAME:-$(basename "${FINAL_MODEL_PATH}")}"
AUTODL_HELPER_SCRIPT="${AUTODL_HELPER_SCRIPT:-${ROOT_DIR}/variational_reasoning/autodl_client.py}"
AUTODL_PYTHON="${AUTODL_PYTHON:-python3}"
AUTODL_NOTIFY_ENABLED="${AUTODL_NOTIFY_ENABLED:-0}"
AUTODL_NOTIFY_ON_STAGE="${AUTODL_NOTIFY_ON_STAGE:-1}"
AUTODL_NOTIFY_ON_EXIT="${AUTODL_NOTIFY_ON_EXIT:-1}"
AUTODL_AUTO_POWEROFF="${AUTODL_AUTO_POWEROFF:-0}"
AUTODL_NOTIFY_NAME="${AUTODL_NOTIFY_NAME:-${FINAL_RUN_NAME}}"
AUTODL_NOTIFY_TITLE_PREFIX="${AUTODL_NOTIFY_TITLE_PREFIX:-Variational Reasoning Pipeline}"
PIPELINE_START_TS="$(date +%s)"
CURRENT_STAGE="startup"

bout() {
  printf '\n[%s] %s\n' "$(date -Is)" "$*"
}

warn() {
  printf '[warn] %s\n' "$*" >&2
}

format_duration() {
  local total_seconds="${1:-0}"
  local hours minutes seconds

  hours=$((total_seconds / 3600))
  minutes=$(((total_seconds % 3600) / 60))
  seconds=$((total_seconds % 60))

  printf '%02d:%02d:%02d\n' "${hours}" "${minutes}" "${seconds}"
}

autodl_notifications_enabled() {
  [[ "${AUTODL_NOTIFY_ENABLED}" == "1" ]]
}

autodl_send_message() {
  local title="$1"
  local content="${2:-}"

  if ! autodl_notifications_enabled; then
    return 0
  fi

  if [[ ! -f "${AUTODL_HELPER_SCRIPT}" ]]; then
    warn "AutoDL helper script not found: ${AUTODL_HELPER_SCRIPT}"
    return 1
  fi

  if ! "${AUTODL_PYTHON}" "${AUTODL_HELPER_SCRIPT}" message \
    --title "${title}" \
    --name "${AUTODL_NOTIFY_NAME}" \
    --content "${content}" >/dev/null; then
    warn "Failed to send AutoDL message: ${title}"
    return 1
  fi
}

autodl_notify_stage() {
  local stage_name="$1"
  local content="${2:-}"

  if [[ "${AUTODL_NOTIFY_ON_STAGE}" != "1" ]]; then
    return 0
  fi

  autodl_send_message "${AUTODL_NOTIFY_TITLE_PREFIX}: ${stage_name}" "${content}" || true
}

autodl_power_off_instance() {
  if [[ "${AUTODL_AUTO_POWEROFF}" != "1" ]]; then
    return 0
  fi

  if [[ ! -f "${AUTODL_HELPER_SCRIPT}" ]]; then
    warn "AutoDL helper script not found: ${AUTODL_HELPER_SCRIPT}"
    return 1
  fi

  if ! "${AUTODL_PYTHON}" "${AUTODL_HELPER_SCRIPT}" power-off >/dev/null; then
    warn "Failed to request AutoDL power off. Set AUTODL_TOKEN and AUTODL_INSTANCE_UUID."
    return 1
  fi
}

autodl_handle_exit() {
  local exit_code="${1:-0}"
  local end_ts duration content

  if [[ "${STATUS_ONLY}" == "1" ]]; then
    return
  fi

  end_ts="$(date +%s)"
  duration="$(format_duration "$((end_ts - PIPELINE_START_TS))")"

  if [[ "${AUTODL_NOTIFY_ON_EXIT}" == "1" ]] && autodl_notifications_enabled; then
    if [[ "${exit_code}" == "0" ]]; then
      content="duration=${duration}; final_mix=${FINAL_MIX_PATH}; final_model=${FINAL_MODEL_PATH}; auto_poweroff=${AUTODL_AUTO_POWEROFF}"
      autodl_send_message "${AUTODL_NOTIFY_TITLE_PREFIX}: pipeline completed" "${content}" || true
    else
      content="duration=${duration}; exit_code=${exit_code}; current_stage=${CURRENT_STAGE}; artifact_root=${ARTIFACT_ROOT}"
      autodl_send_message "${AUTODL_NOTIFY_TITLE_PREFIX}: pipeline failed" "${content}" || true
    fi
  fi

  if [[ "${exit_code}" == "0" && "${AUTODL_AUTO_POWEROFF}" == "1" ]]; then
    autodl_power_off_instance || true
  fi
}

has_model_dir() {
  local path="$1"
  [[ -f "${path}/model.safetensors" ]]
}

is_complete_dataset_dir() {
  local path="$1"
  [[ -f "${path}/dataset_dict.json" && -f "${path}/train/state.json" ]]
}

has_parquet_dataset() {
  local path="$1"
  compgen -G "${path}/data/*.parquet" >/dev/null
}

ensure_path_exists() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

count_words() {
  local count=0
  local item
  for item in $1; do
    count=$((count + 1))
  done
  printf '%s\n' "${count}"
}

contains_smoke_marker() {
  local path="$1"
  [[ "$(basename "${path}")" == *smoke* ]]
}

split_count() {
  local count=0
  local split_idx
  for split_idx in ${SPLIT_IDS}; do
    count=$((count + 1))
  done
  printf '%s\n' "${count}"
}

count_complete_split_outputs() {
  local suffix="$1"
  local count=0
  local split_idx
  local output_dir

  for split_idx in ${SPLIT_IDS}; do
    output_dir="${ARTIFACT_ROOT}/$(basename "${POSTERIOR_MODEL_PATH}")-${split_idx}${suffix}"
    if is_complete_dataset_dir "${output_dir}"; then
      count=$((count + 1))
    fi
  done

  printf '%s\n' "${count}"
}

print_stage_status() {
  local total_splits sample_count initial_logp_count posterior_logp_count next_stage
  total_splits="$(split_count)"
  sample_count="$(count_complete_split_outputs "")"
  initial_logp_count="$(count_complete_split_outputs "-initial_logps")"
  posterior_logp_count="$(count_complete_split_outputs "-posterior_logps")"

  printf '[status] smoke_mode=%s\n' "${SMOKE_MODE}"
  printf '[status] fast_mode=%s\n' "${FAST_MODE}"
  printf '[status] base_model=%s\n' "$(if [[ -d "${BASE_MODEL_PATH}" ]]; then echo ready; else echo missing; fi)"
  printf '[status] initial_model=%s (%s)\n' "$(if has_model_dir "${INITIAL_MODEL_PATH}"; then echo ready; else echo missing; fi)" "${INITIAL_MODEL_PATH}"
  printf '[status] posterior_model=%s (%s)\n' "$(if has_model_dir "${POSTERIOR_MODEL_PATH}"; then echo ready; else echo missing; fi)" "${POSTERIOR_MODEL_PATH}"
  printf '[status] posterior_samples=%s/%s\n' "${sample_count}" "${total_splits}"
  printf '[status] initial_logps=%s/%s\n' "${initial_logp_count}" "${total_splits}"
  printf '[status] posterior_logps=%s/%s\n' "${posterior_logp_count}" "${total_splits}"
  printf '[status] final_mix=%s (%s)\n' "$(if has_parquet_dataset "${FINAL_MIX_PATH}"; then echo ready; else echo missing; fi)" "${FINAL_MIX_PATH}"
  printf '[status] final_model=%s (%s)\n' "$(if has_model_dir "${FINAL_MODEL_PATH}"; then echo ready; else echo missing; fi)" "${FINAL_MODEL_PATH}"

  if ! has_model_dir "${INITIAL_MODEL_PATH}"; then
    next_stage="1. train the initial reasoning model"
  elif ! has_model_dir "${POSTERIOR_MODEL_PATH}"; then
    next_stage="2. train the variational posterior"
  elif [[ "${sample_count}" != "${total_splits}" ]]; then
    next_stage="3. sample posterior responses"
  elif [[ "${initial_logp_count}" != "${total_splits}" ]]; then
    next_stage="4. score posterior samples with the initial reasoning model"
  elif [[ "${posterior_logp_count}" != "${total_splits}" ]]; then
    next_stage="5. score posterior samples with the posterior model"
  elif ! has_parquet_dataset "${FINAL_MIX_PATH}"; then
    next_stage="6. build the local GML dataset"
  elif ! has_model_dir "${FINAL_MODEL_PATH}"; then
    next_stage="8. train the final reasoning model"
  else
    next_stage="completed"
  fi

  printf '[status] next_stage=%s\n' "${next_stage}"
}

validate_run_configuration() {
  local seed_count split_id_count

  if [[ "${SMOKE_MODE}" == "1" ]]; then
    return
  fi

  if [[ "${FAST_MODE}" == "1" ]]; then
    if [[ "${INITIAL_MODEL_PATH}" == "${AUTODL_OUTPUT_ROOT}/Initial-Reasoning-0.6B" || "${POSTERIOR_MODEL_PATH}" == "${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B" || "${FINAL_MODEL_PATH}" == "${AUTODL_OUTPUT_ROOT}/Variational-Reasoning-0.6B-GML" || "${FINAL_MIX_PATH}" == "${AUTODL_OUTPUT_ROOT}/Variational-Posterior-0.6B-GML-mix" || "${ARTIFACT_ROOT}" == "${AUTODL_OUTPUT_ROOT}/artifacts/variational_reasoning" ]]; then
      echo "FAST_MODE=1 cannot write to the formal full-run output paths. Use the default -4096 paths or set custom paths." >&2
      exit 1
    fi
    return
  fi

  if [[ -n "${MAX_SAMPLES}" ]]; then
    echo "MAX_SAMPLES=${MAX_SAMPLES} is a smoke-only override. Unset it for a full run." >&2
    exit 1
  fi

  if [[ -n "${TRAIN_MAX_SAMPLES}" ]]; then
    echo "TRAIN_MAX_SAMPLES=${TRAIN_MAX_SAMPLES} is a smoke-only override. Unset it for a full run." >&2
    exit 1
  fi

  if [[ -n "${TRAIN_MAX_STEPS}" ]]; then
    echo "TRAIN_MAX_STEPS=${TRAIN_MAX_STEPS} is a smoke-only override. Unset it for a full run." >&2
    exit 1
  fi

  if [[ -n "${FINAL_TRAIN_MAX_SAMPLES:-}" ]]; then
    echo "FINAL_TRAIN_MAX_SAMPLES=${FINAL_TRAIN_MAX_SAMPLES} is a smoke-only override. Unset it for a full run." >&2
    exit 1
  fi

  if contains_smoke_marker "${INITIAL_MODEL_PATH}" || contains_smoke_marker "${POSTERIOR_MODEL_PATH}" || contains_smoke_marker "${FINAL_MODEL_PATH}" || contains_smoke_marker "${FINAL_MIX_PATH}" || contains_smoke_marker "${ARTIFACT_ROOT}"; then
    echo "Detected _smoke_ path while SMOKE_MODE=0. Use formal output paths for a full run." >&2
    exit 1
  fi

  seed_count="$(count_words "${SEEDS}")"
  split_id_count="$(count_words "${SPLIT_IDS}")"
  if [[ "${seed_count}" != "${EXPECTED_FULL_SPLITS}" ]]; then
    warn "SEEDS has ${seed_count} entries; the default full run expects ${EXPECTED_FULL_SPLITS} posterior splits."
  fi
  if [[ "${split_id_count}" != "${EXPECTED_FULL_SPLITS}" ]]; then
    warn "SPLIT_IDS has ${split_id_count} entries; the default full run expects ${EXPECTED_FULL_SPLITS} scoring splits."
  fi
}

print_run_configuration() {
  printf '[config] smoke_mode=%s\n' "${SMOKE_MODE}"
  printf '[config] fast_mode=%s\n' "${FAST_MODE}"
  printf '[config] base_model=%s\n' "${BASE_MODEL_PATH}"
  printf '[config] llama_factory_python=%s\n' "${LLAMA_FACTORY_PYTHON}"
  printf '[config] llama_factory_torchrun=%s\n' "${LLAMA_FACTORY_TORCHRUN}"
  printf '[config] llama_factory_deepspeed=%s\n' "${LLAMA_FACTORY_DEEPSPEED}"
  printf '[config] skythought_python=%s\n' "${SKYTHOUGHT_PYTHON}"
  printf '[config] initial_train_dataset=%s\n' "${INITIAL_TRAIN_DATASET_NAME}"
  printf '[config] posterior_train_dataset=%s\n' "${POSTERIOR_TRAIN_DATASET_NAME}"
  printf '[config] initial_model=%s\n' "${INITIAL_MODEL_PATH}"
  printf '[config] posterior_model=%s\n' "${POSTERIOR_MODEL_PATH}"
  printf '[config] final_mix=%s\n' "${FINAL_MIX_PATH}"
  printf '[config] final_model=%s\n' "${FINAL_MODEL_PATH}"
  printf '[config] artifact_root=%s\n' "${ARTIFACT_ROOT}"
  printf '[config] seeds=%s\n' "${SEEDS}"
  printf '[config] split_ids=%s\n' "${SPLIT_IDS}"
  printf '[config] posterior_sample_backend=%s\n' "${POSTERIOR_SAMPLE_BACKEND}"
  printf '[config] run_initial_train=%s\n' "${RUN_INITIAL_TRAIN}"
  printf '[config] run_posterior_train=%s\n' "${RUN_POSTERIOR_TRAIN}"
  printf '[config] run_posterior_sample=%s\n' "${RUN_POSTERIOR_SAMPLE}"
  printf '[config] run_initial_logp=%s\n' "${RUN_INITIAL_LOGP}"
  printf '[config] run_posterior_logp=%s\n' "${RUN_POSTERIOR_LOGP}"
  printf '[config] run_build_gml=%s\n' "${RUN_BUILD_GML}"
  printf '[config] run_final_train=%s\n' "${RUN_FINAL_TRAIN}"
  printf '[config] autodl_notify_enabled=%s\n' "${AUTODL_NOTIFY_ENABLED}"
  printf '[config] autodl_auto_poweroff=%s\n' "${AUTODL_AUTO_POWEROFF}"
  printf '[config] max_samples=%s\n' "${MAX_SAMPLES:-}"
  printf '[config] train_max_samples=%s\n' "${TRAIN_MAX_SAMPLES:-}"
  printf '[config] final_train_max_samples=%s\n' "${FINAL_TRAIN_MAX_SAMPLES:-}"
  printf '[config] train_num_epochs=%s\n' "${TRAIN_NUM_EPOCHS:-}"
  printf '[config] train_max_steps=%s\n' "${TRAIN_MAX_STEPS:-}"
  printf '[config] train_cutoff_len=%s\n' "${TRAIN_CUTOFF_LEN:-}"
}

bespoke_args=()
if [[ -d "${BESPOKE_REFORMATTED_PATH}/data" ]]; then
  if compgen -G "${BESPOKE_REFORMATTED_PATH}/data/*.parquet" >/dev/null; then
    bespoke_args=(--bespoke_dataset_path "${BESPOKE_REFORMATTED_PATH}")
  else
    bespoke_args=(--bespoke_dataset_name "${BESPOKE_REFORMATTED_NAME}")
  fi
else
  bespoke_args=(--bespoke_dataset_name "${BESPOKE_REFORMATTED_NAME}")
fi

ensure_path_exists "${BASE_MODEL_PATH}" "base model"
ensure_path_exists "${INITIAL_TRAIN_DATASET_PATH}" "initial training dataset"
ensure_path_exists "${POSTERIOR_TRAIN_DATASET_PATH}" "posterior training dataset"

mkdir -p "${RUNTIME_CACHE_ROOT}" "${ARTIFACT_ROOT}" "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}"

train_deepspeed_args=()
if [[ -n "${TRAIN_DEEPSPEED_CONFIG}" ]]; then
  train_deepspeed_args=("deepspeed=${TRAIN_DEEPSPEED_CONFIG}")
fi

train_common_optional_args=()
if [[ -n "${TRAIN_MAX_STEPS}" ]]; then
  train_common_optional_args+=("max_steps=${TRAIN_MAX_STEPS}")
fi
if [[ -n "${TRAIN_NUM_EPOCHS}" ]]; then
  train_common_optional_args+=("num_train_epochs=${TRAIN_NUM_EPOCHS}")
fi
if [[ -n "${TRAIN_SAVE_STEPS}" ]]; then
  train_common_optional_args+=("save_steps=${TRAIN_SAVE_STEPS}")
fi
if [[ -n "${TRAIN_SAVE_TOTAL_LIMIT}" ]]; then
  train_common_optional_args+=("save_total_limit=${TRAIN_SAVE_TOTAL_LIMIT}")
fi
if [[ -n "${TRAIN_LOGGING_STEPS}" ]]; then
  train_common_optional_args+=("logging_steps=${TRAIN_LOGGING_STEPS}")
fi
if [[ -n "${TRAIN_CUTOFF_LEN}" ]]; then
  train_common_optional_args+=("cutoff_len=${TRAIN_CUTOFF_LEN}")
fi
if [[ -n "${TRAIN_OVERWRITE_OUTPUT_DIR}" ]]; then
  train_common_optional_args+=("overwrite_output_dir=${TRAIN_OVERWRITE_OUTPUT_DIR}")
fi
if [[ -n "${TRAIN_REPORT_TO}" ]]; then
  train_common_optional_args+=("report_to=${TRAIN_REPORT_TO}")
fi
if [[ -n "${TRAIN_PLOT_LOSS}" ]]; then
  train_common_optional_args+=("plot_loss=${TRAIN_PLOT_LOSS}")
fi

stage_train_optional_args=("${train_common_optional_args[@]}")
if [[ -n "${TRAIN_MAX_SAMPLES}" ]]; then
  stage_train_optional_args+=("max_samples=${TRAIN_MAX_SAMPLES}")
fi

final_train_optional_args=("${train_common_optional_args[@]}")
if [[ -n "${FINAL_TRAIN_MAX_SAMPLES:-}" ]]; then
  final_train_optional_args+=("max_samples=${FINAL_TRAIN_MAX_SAMPLES}")
fi

pipeline_data_args=()
if [[ -n "${MAX_SAMPLES}" ]]; then
  pipeline_data_args+=(--max_samples "${MAX_SAMPLES}")
fi

posterior_sample_args=("${pipeline_data_args[@]}")
if [[ -n "${POSTERIOR_SAMPLE_DATASET_PATH}" ]]; then
  posterior_sample_args+=(--dataset_path "${POSTERIOR_SAMPLE_DATASET_PATH}")
fi

build_gml_args=(
  --posterior_name "${POSTERIOR_MODEL_PATH}"
  --artifacts_root "${ARTIFACT_ROOT}"
  --output_dir "${FINAL_MIX_PATH}"
  "${bespoke_args[@]}"
)
if [[ -n "${SPLIT_IDS}" ]]; then
  build_gml_args+=(--split_ids "${SPLIT_IDS}")
fi
if [[ -n "${NUM_SPLITS}" ]]; then
  build_gml_args+=(--num_splits "${NUM_SPLITS}")
fi
if [[ -n "${MAX_SAMPLES}" ]]; then
  build_gml_args+=(--max_samples "${MAX_SAMPLES}")
fi

INITIAL_DATASET_DIR="${INITIAL_DATASET_DIR:-$(dirname "$(dirname "$(dirname "${INITIAL_TRAIN_DATASET_PATH}")")")}"
POSTERIOR_DATASET_DIR="${POSTERIOR_DATASET_DIR:-$(dirname "$(dirname "$(dirname "${POSTERIOR_TRAIN_DATASET_PATH}")")")}"
FINAL_DATASET_DIR="$(dirname "${FINAL_MIX_PATH}")"
FINAL_DATASET_NAME="$(basename "${FINAL_MIX_PATH}")"

validate_run_configuration
print_run_configuration
print_stage_status
if [[ "${STATUS_ONLY}" == "1" ]]; then
  exit 0
fi

trap 'autodl_handle_exit $? ' EXIT

compute_constant_loss_normalizer() {
  local dataset_path="$1"
  local cutoff_len="${2:-4096}"
  local max_samples="${3:-}"
  local label="${4:-dataset}"
  local normalizer_args output value

  normalizer_args=(
    --dataset_path "${dataset_path}"
    --base_model_name "${BASE_MODEL_PATH}"
    --cutoff_len "${cutoff_len}"
  )

  if [[ -n "${max_samples}" ]]; then
    normalizer_args+=(--max_samples "${max_samples}")
  fi

  output="$(cd "${LLAMA_FACTORY_DIR}" && "${LLAMA_FACTORY_PYTHON}" -m variational_reasoning.data_process.compute_normalizer "${normalizer_args[@]}")"
  printf '%s\n' "${output}" >&2

  value="$(printf '%s\n' "${output}" | awk -F': ' '/constant loss normalizer:/ {print $2}' | tail -n 1)"
  if [[ -z "${value}" ]]; then
    echo "Failed to parse constant loss normalizer for ${label}." >&2
    return 1
  fi

  printf '%s\n' "${value}"
}

if [[ "${RUN_INITIAL_TRAIN}" == "1" ]]; then
  CURRENT_STAGE="initial training"
  if has_model_dir "${INITIAL_MODEL_PATH}" && [[ "${FORCE_TRAIN}" != "1" ]]; then
    bout "skip initial training: ${INITIAL_MODEL_PATH} already exists"
    autodl_notify_stage "initial training" "skipped; output already exists at ${INITIAL_MODEL_PATH}"
  else
    bout "compute normalizer for initial training dataset"
    initial_normalizer="$(compute_constant_loss_normalizer "${INITIAL_TRAIN_DATASET_PATH}" "${TRAIN_CUTOFF_LEN}" "${TRAIN_MAX_SAMPLES}" "initial training dataset")"

    bout "start initial training with constant_loss_normalizer=${initial_normalizer}"
    MASTER_PORT="${INITIAL_MASTER_PORT}" bash "${INITIAL_TRAIN_SCRIPT}" \
      "${train_deepspeed_args[@]}" \
      "model_name_or_path=${BASE_MODEL_PATH}" \
      "dataset=${INITIAL_TRAIN_DATASET_NAME}" \
      "dataset_dir=${INITIAL_DATASET_DIR}" \
      "output_dir=${INITIAL_MODEL_PATH}" \
      "run_name=${INITIAL_RUN_NAME}" \
      "constant_loss_normalizer=${initial_normalizer}" \
      "${stage_train_optional_args[@]}"
    autodl_notify_stage "initial training" "completed; dataset=${INITIAL_TRAIN_DATASET_NAME}; output=${INITIAL_MODEL_PATH}; max_samples=${TRAIN_MAX_SAMPLES:-all}; cutoff_len=${TRAIN_CUTOFF_LEN}"
  fi
fi

if [[ "${RUN_POSTERIOR_TRAIN}" == "1" ]]; then
  CURRENT_STAGE="posterior training"
  if has_model_dir "${POSTERIOR_MODEL_PATH}" && [[ "${FORCE_TRAIN}" != "1" ]]; then
    bout "skip posterior training: ${POSTERIOR_MODEL_PATH} already exists"
    autodl_notify_stage "posterior training" "skipped; output already exists at ${POSTERIOR_MODEL_PATH}"
  else
    bout "compute normalizer for posterior training dataset"
    posterior_normalizer="$(compute_constant_loss_normalizer "${POSTERIOR_TRAIN_DATASET_PATH}" "${TRAIN_CUTOFF_LEN}" "${TRAIN_MAX_SAMPLES}" "posterior training dataset")"

    bout "start posterior training with constant_loss_normalizer=${posterior_normalizer}"
    MASTER_PORT="${POSTERIOR_MASTER_PORT}" bash "${POSTERIOR_TRAIN_SCRIPT}" \
      "${train_deepspeed_args[@]}" \
      "model_name_or_path=${BASE_MODEL_PATH}" \
      "dataset=${POSTERIOR_TRAIN_DATASET_NAME}" \
      "dataset_dir=${POSTERIOR_DATASET_DIR}" \
      "output_dir=${POSTERIOR_MODEL_PATH}" \
      "run_name=${POSTERIOR_RUN_NAME}" \
      "constant_loss_normalizer=${posterior_normalizer}" \
      "${stage_train_optional_args[@]}"
    autodl_notify_stage "posterior training" "completed; dataset=${POSTERIOR_TRAIN_DATASET_NAME}; output=${POSTERIOR_MODEL_PATH}; max_samples=${TRAIN_MAX_SAMPLES:-all}; cutoff_len=${TRAIN_CUTOFF_LEN}"
  fi
fi

if [[ "${RUN_POSTERIOR_SAMPLE}" == "1" ]]; then
  CURRENT_STAGE="posterior sampling"
  bout "start posterior sampling for seeds: ${SEEDS}"
  POSTERIOR_MODEL="${POSTERIOR_MODEL_PATH}" \
  SEEDS="${SEEDS}" \
  ARTIFACT_ROOT="${ARTIFACT_ROOT}" \
  POSTERIOR_SAMPLE_BACKEND="${POSTERIOR_SAMPLE_BACKEND}" \
  bash "${POSTERIOR_SAMPLE_SCRIPT}" "${posterior_sample_args[@]}"
  autodl_notify_stage "posterior sampling" "completed; seeds=${SEEDS}; artifact_root=${ARTIFACT_ROOT}; max_samples=${MAX_SAMPLES:-all}; max_tokens=${POSTERIOR_SAMPLE_MAX_TOKENS:-default}"
fi

if [[ "${RUN_INITIAL_LOGP}" == "1" ]]; then
  CURRENT_STAGE="initial-model logp scoring"
  bout "start initial-model logp scoring"
  POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH}" \
  INITIAL_MODEL_PATH="${INITIAL_MODEL_PATH}" \
  SPLITS="${SPLIT_IDS}" \
  ARTIFACT_ROOT="${ARTIFACT_ROOT}" \
  MASTER_PORT="${INITIAL_LOGP_MASTER_PORT}" \
  bash "${INITIAL_LOGP_SCRIPT}" "${bespoke_args[@]}" "${pipeline_data_args[@]}"
  autodl_notify_stage "initial-model logp scoring" "completed; splits=${SPLIT_IDS}; artifact_root=${ARTIFACT_ROOT}; max_samples=${MAX_SAMPLES:-all}"
fi

if [[ "${RUN_POSTERIOR_LOGP}" == "1" ]]; then
  CURRENT_STAGE="posterior-model logp scoring"
  bout "start posterior-model logp scoring"
  POSTERIOR_MODEL_PATH="${POSTERIOR_MODEL_PATH}" \
  SPLITS="${SPLIT_IDS}" \
  ARTIFACT_ROOT="${ARTIFACT_ROOT}" \
  MASTER_PORT="${POSTERIOR_LOGP_MASTER_PORT}" \
  bash "${POSTERIOR_LOGP_SCRIPT}" "${pipeline_data_args[@]}"
  autodl_notify_stage "posterior-model logp scoring" "completed; splits=${SPLIT_IDS}; artifact_root=${ARTIFACT_ROOT}; max_samples=${MAX_SAMPLES:-all}"
fi

if [[ "${RUN_BUILD_GML}" == "1" ]]; then
  CURRENT_STAGE="build GML dataset"
  bout "build local GML dataset"
  "${LLAMA_FACTORY_PYTHON}" "${BUILD_GML_SCRIPT}" "${build_gml_args[@]}"
  autodl_notify_stage "build GML dataset" "completed; output=${FINAL_MIX_PATH}; artifact_root=${ARTIFACT_ROOT}; max_samples=${MAX_SAMPLES:-all}"
fi

if [[ "${RUN_FINAL_TRAIN}" == "1" ]]; then
  CURRENT_STAGE="final training"
  if has_model_dir "${FINAL_MODEL_PATH}" && [[ "${FORCE_TRAIN}" != "1" ]]; then
    bout "skip final training: ${FINAL_MODEL_PATH} already exists"
    autodl_notify_stage "final training" "skipped; output already exists at ${FINAL_MODEL_PATH}"
  else
    bout "compute normalizer for final GML dataset"
    final_normalizer="$(compute_constant_loss_normalizer "${FINAL_MIX_PATH}" "${TRAIN_CUTOFF_LEN}" "${FINAL_TRAIN_MAX_SAMPLES:-}" "final GML dataset")"

    bout "start final training with constant_loss_normalizer=${final_normalizer}"
    MASTER_PORT="${FINAL_MASTER_PORT}" bash "${FINAL_TRAIN_SCRIPT}" \
      "${train_deepspeed_args[@]}" \
      "model_name_or_path=${BASE_MODEL_PATH}" \
      "dataset_dir=${FINAL_DATASET_DIR}" \
      "dataset=${FINAL_DATASET_NAME}" \
      "output_dir=${FINAL_MODEL_PATH}" \
      "run_name=${FINAL_RUN_NAME}" \
      "constant_loss_normalizer=${final_normalizer}" \
      "${final_train_optional_args[@]}"
    autodl_notify_stage "final training" "completed; dataset=${FINAL_DATASET_NAME}; output=${FINAL_MODEL_PATH}; max_samples=${FINAL_TRAIN_MAX_SAMPLES:-all}; cutoff_len=${TRAIN_CUTOFF_LEN}"
  fi
fi

CURRENT_STAGE="completed"
print_stage_status
bout "pipeline completed"
