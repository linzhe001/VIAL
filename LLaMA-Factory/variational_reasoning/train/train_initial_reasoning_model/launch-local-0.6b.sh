#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
LLAMA_FACTORY_DIR="${ROOT_DIR}/LLaMA-Factory"
PYTHON_BIN="${ROOT_DIR}/.miniforge3/envs/llama_factory/bin/python"
TORCHRUN_BIN="${ROOT_DIR}/.miniforge3/envs/llama_factory/bin/torchrun"
CONFIG_PATH="${LLAMA_FACTORY_DIR}/examples/variational_reasoning/initial_reasoning_model.yaml"

export XDG_CACHE_HOME="${ROOT_DIR}/.cache"
export HF_HOME="${ROOT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export MPLCONFIGDIR="${ROOT_DIR}/.cache/matplotlib"
export WANDB_MODE="${WANDB_MODE:-offline}"

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPU_COUNT="$("${PYTHON_BIN}" - <<'PY'
import torch
count = torch.cuda.device_count()
print(count if count > 0 else 1)
PY
)"
NPROC_PER_NODE="${NPROC_PER_NODE:-${GPU_COUNT}}"

cd "${LLAMA_FACTORY_DIR}"

exec "${TORCHRUN_BIN}" \
  --nnodes 1 \
  --node_rank 0 \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  "${LLAMA_FACTORY_DIR}/src/train.py" \
  "${CONFIG_PATH}" \
  "$@"
