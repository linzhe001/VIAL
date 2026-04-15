# Qwen3-VL Pipeline Environment Mapping

## Purpose

This note records the environment split that is now recommended for running the BreaKHis variational-reasoning pipeline with `models/Qwen3-VL-2B-Thinking`.

The important constraint is that the full pipeline should **not** run in one legacy environment anymore. `Qwen3-VL` needs:

- one environment for `vllm` posterior sampling
- one environment for `LLaMA-Factory` training, logp scoring, and GML building

## Current Recommended Environments

### 1. Sampling Environment

Use:

- `/autodl-fs/data/envs/verl/bin/python`

This environment is used for:

- posterior sampling
- `variational_reasoning/run_vllm_posterior_batch.sh`
- `variational_reasoning/sample_from_variational_posterior.py`

This path is controlled by:

- `SKYTHOUGHT_PYTHON`

Current status:

- `vllm==0.11.0` is installed in `/autodl-fs/data/envs/verl`
- this is the environment that should be used whenever the pipeline needs `vllm.LLM(...)`

### 2. Training / LogP / Data Environment

Use:

- `/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python`
- `/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun`
- `/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed`

This environment is used for:

- posterior training
- initial logp scoring
- posterior logp scoring
- GML building
- final training

These paths are controlled by:

- `LLAMA_FACTORY_PYTHON`
- `LLAMA_FACTORY_TORCHRUN`
- `LLAMA_FACTORY_DEEPSPEED`

Current status:

- `llamafactory==0.9.4.dev0`
- `transformers==4.57.6`
- `tokenizers==0.22.2`
- `torch==2.7.0`
- `deepspeed==0.16.9`
- direct `transformers` import now recognizes `qwen3_vl`

## Why The Old `llama_factory` Environment Is No Longer Recommended

The older root-disk environment at `/root/miniconda3/envs/llama_factory` previously had:

- `transformers==4.52.4`
- no `qwen3_vl` architecture support

The local model config in `models/Qwen3-VL-2B-Thinking/config.json` declares:

- `model_type: qwen3_vl`

Because of that, the old `llama_factory` environment should be treated as legacy for this workflow. It may still work for older tasks, but it should not be treated as the default environment for the `Qwen3-VL` BreaKHis pipeline.

## Stage Mapping

For `variational_reasoning/run-local-0.6b-gml-4096-autodl.sh` and the downstream `run-local-0.6b-gml-pipeline.sh`, the intended mapping is:

1. initial training
   use `llama_factory_qwen3vl`
2. posterior training
   use `llama_factory_qwen3vl`
3. posterior sampling
   use `verl`
4. initial logp scoring
   use `llama_factory_qwen3vl`
5. posterior logp scoring
   use `llama_factory_qwen3vl`
6. build GML
   use `llama_factory_qwen3vl`
7. final training
   use `llama_factory_qwen3vl`

Only the posterior sampling stage should switch to the `verl` environment.

## Current Wrapper Defaults

`variational_reasoning/run-local-0.6b-gml-4096-autodl.sh` now defaults to:

```bash
LLAMA_FACTORY_PYTHON=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python
LLAMA_FACTORY_TORCHRUN=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun
LLAMA_FACTORY_DEEPSPEED=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed
SKYTHOUGHT_PYTHON=/autodl-fs/data/envs/verl/bin/python
```

This is the expected baseline for `Qwen3-VL-2B-Thinking`.

## Dataset Notes

The current BreaKHis source dataset path is:

- `/autodl-fs/data/BreakHis_data`

A 1-sample smoke dataset has also been prepared at:

- `/root/VIAL/datasets/breakhis_variational_posterior`

This can be used to validate the posterior sampling and later logp/GML stages before running a larger job.

## Practical Rule

For this project, use the following rule unless a script explicitly needs something else:

- anything that calls `vllm` uses `/autodl-fs/data/envs/verl`
- anything that trains, scores logp, or builds GML uses `/autodl-fs/data/envs/llama_factory_qwen3vl`
