#!/usr/bin/env bash

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="${ROOT_DIR}"
export MAMBA_ROOT_PREFIX="${ROOT_DIR}/.miniforge3"

if [[ ! -x "${MAMBA_ROOT_PREFIX}/micromamba" ]]; then
  echo "micromamba not found at ${MAMBA_ROOT_PREFIX}/micromamba" >&2
  return 1 2>/dev/null || exit 1
fi

eval "$("${MAMBA_ROOT_PREFIX}/micromamba" shell hook -s bash -r "${MAMBA_ROOT_PREFIX}")"

echo "micromamba shell initialized for ${ROOT_DIR}"
echo "Available envs: bootstrap, llama_factory, skythought"
echo "Use: micromamba activate llama_factory"
