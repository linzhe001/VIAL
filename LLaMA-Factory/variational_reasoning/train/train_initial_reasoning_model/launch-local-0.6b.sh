#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
LLAMA_FACTORY_DIR="${ROOT_DIR}/LLaMA-Factory"
PYTHON_BIN="${LLAMA_FACTORY_PYTHON:-/root/miniconda3/envs/llama_factory/bin/python}"
TORCHRUN_BIN="${LLAMA_FACTORY_TORCHRUN:-/root/miniconda3/envs/llama_factory/bin/torchrun}"
AUTODL_OUTPUT_ROOT="${AUTODL_OUTPUT_ROOT:-/root/autodl-fs/output}"
RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${AUTODL_OUTPUT_ROOT}/.cache}"
CONFIG_PATH="${LLAMA_FACTORY_DIR}/examples/variational_reasoning/initial_reasoning_model.yaml"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${RUNTIME_CACHE_ROOT}}"
export HF_HOME="${HF_HOME:-${RUNTIME_CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RUNTIME_CACHE_ROOT}/matplotlib}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${RUNTIME_CACHE_ROOT}/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${RUNTIME_CACHE_ROOT}/triton}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${AUTODL_OUTPUT_ROOT}/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${RUNTIME_CACHE_ROOT}/wandb}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-${RUNTIME_CACHE_ROOT}/wandb_config}"

mkdir -p "${RUNTIME_CACHE_ROOT}" "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}"

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
SINGLE_GPU_DEEPSPEED_GLOO="${SINGLE_GPU_DEEPSPEED_GLOO:-0}"
if [[ "${SINGLE_GPU_DEEPSPEED_GLOO}" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  export DEEPSPEED_DIST_BACKEND="${DEEPSPEED_DIST_BACKEND:-gloo}"
fi

GPU_COUNT="$("${PYTHON_BIN}" - <<'PY'
import torch
count = torch.cuda.device_count()
print(count if count > 0 else 1)
PY
)"
NPROC_PER_NODE="${NPROC_PER_NODE:-${GPU_COUNT}}"
if [[ "${SINGLE_GPU_DEEPSPEED_GLOO}" == "1" ]]; then
  NPROC_PER_NODE=1
fi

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
