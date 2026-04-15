# Agent Notes

## Workspace

- Current working directory: `/root/VIAL`
- Updated at: `2026-04-15` (UTC)

## Shell / Python Baseline

Current shell commonly resolves to the Miniconda base Python path:

- `which python`: `/root/miniconda3/bin/python`

That does **not** mean the shell is already in the correct environment for the BreaKHis `Qwen3-VL` pipeline. For this workflow, the environment should be selected explicitly.

## Recommended Environments For Qwen3-VL

### 1. vLLM Sampling Environment

Path:

- `/autodl-fs/data/envs/verl`

Main executables:

- `/autodl-fs/data/envs/verl/bin/python`

Use this environment for:

- posterior sampling
- `variational_reasoning/run_vllm_posterior_batch.sh`
- `variational_reasoning/sample_from_variational_posterior.py`

Current status:

- `vllm==0.11.0` installed

### 2. LLaMA-Factory Training Environment

Path:

- `/autodl-fs/data/envs/llama_factory_qwen3vl`

Main executables:

- `/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python`
- `/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun`
- `/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed`

Use this environment for:

- posterior training
- initial logp scoring
- posterior logp scoring
- GML building
- final training

Current status:

- `llamafactory==0.9.4.dev0`
- `transformers==4.57.6`
- `tokenizers==0.22.2`
- `torch==2.7.0`
- `deepspeed==0.16.9`
- supports `qwen3_vl` in `transformers`

## Legacy Environments

These environments still exist, but they should not be treated as the default path for the `Qwen3-VL` BreaKHis pipeline:

- `base` -> `/root/miniconda3`
- `llama_factory` -> `/root/miniconda3/envs/llama_factory`
- `skythought` -> `/root/miniconda3/envs/skythought`

Reason:

- the older `llama_factory` environment previously had `transformers==4.52.4`
- that stack did not recognize `qwen3_vl`
- the new pipeline therefore uses the two `/autodl-fs/data/envs/...` environments instead

## Repo Environment Helper

File:

- `activate_envs.sh`

This helper still describes a repo-local micromamba layout, but for the current AutoDL `Qwen3-VL` workflow the practical environment entry points are the two explicit paths under `/autodl-fs/data/envs`.

## Dataset Notes

Primary source dataset path:

- `/autodl-fs/data/BreakHis_data`

Prepared smoke dataset path:

- `/autodl-fs/data/datasets/breakhis_variational_posterior_smoke_1`

The smoke dataset is intended for 1-sample end-to-end validation before running larger jobs.

## Training Entrypoints

Use these two scripts as the primary entrypoints for the current BreaKHis `Qwen3-VL` workflow:

- smoke / 1-sample validation:
  - `variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh`
- full training pipeline:
  - `variational_reasoning/run-breakhis-full-train-autodl.sh`

Both scripts are aligned to:

```bash
LLAMA_FACTORY_PYTHON=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python
LLAMA_FACTORY_TORCHRUN=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun
LLAMA_FACTORY_DEEPSPEED=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed
SKYTHOUGHT_PYTHON=/autodl-fs/data/envs/verl/bin/python
```

Interpretation:

- `vllm` sampling goes through `verl`
- train/logp/GML/final-train go through `llama_factory_qwen3vl`

Operational notes:

- `run-breakhis-single-sample-smoke-autodl.sh` creates the 1-sample smoke dataset under `/autodl-fs/data/datasets/` and runs posterior sample -> initial logp -> posterior logp -> build GML.
- `run-breakhis-full-train-autodl.sh` is the configurable full-run launcher for posterior training, posterior sampling, logp scoring, GML building, and final training.
- In both scripts, dataset paths, output paths, and model paths are grouped near the top for easy modification.
