# Qwen3-VL Environment Rebuild From Scratch

## Purpose

This note records how to rebuild the current working AutoDL setup for the BreaKHis `Qwen3-VL-2B-Thinking` variational-reasoning pipeline from zero.

It reflects the environment state that was validated on `2026-04-15` in this repo.

The pipeline is intentionally split into two Python environments:

- `verl`: used for `vllm` posterior sampling
- `llama_factory_qwen3vl`: used for training, logp scoring, and GML building

## Paths

Recommended environment roots:

- `/autodl-fs/data/envs/verl`
- `/autodl-fs/data/envs/llama_factory_qwen3vl`

Model path used in this repo:

- `/root/VIAL/models/Qwen3-VL-2B-Thinking`

Dataset root used in this repo:

- `/autodl-fs/data/BreakHis_data`

## Verified Versions

### 1. `verl` sampling environment

Python:

- `python==3.12.13`

Verified key packages:

- `torch==2.8.0+cu128`
- `vllm==0.11.0`
- `transformers==4.57.6`
- `tokenizers==0.22.2`
- `datasets==4.8.4`
- `pyarrow==23.0.1`
- `accelerate==1.13.0`
- `peft==0.19.0`
- `trl==1.1.0`
- `omegaconf==2.3.0`
- `huggingface_hub==0.36.2`
- `numpy==2.2.6`
- `jinja2==3.1.6`
- `sentencepiece==0.2.1`
- `Pillow==12.2.0`
- `PyYAML==6.0.3`
- `tqdm==4.67.3`

### 2. `llama_factory_qwen3vl` training/logp/GML environment

Python:

- `python==3.12.13`

Important note:

- although `llamafactory==0.9.4.dev0` still declares an older static `datasets` upper bound, the current working Qwen3-VL pipeline needs `datasets==4.8.4` here as well so it can read posterior sample artifacts written by the `verl` environment

Verified key packages:

- `torch==2.7.0+cu126`
- `transformers==4.57.6`
- `tokenizers==0.22.2`
- `deepspeed==0.16.9`
- `llamafactory==0.9.4.dev0`
- `datasets==4.8.4`
- `pyarrow==23.0.1`
- `accelerate==1.7.0`
- `peft==0.15.2`
- `trl==0.9.6`
- `omegaconf==2.3.0`
- `huggingface_hub==0.36.2`
- `numpy==1.26.4`
- `jinja2==3.1.6`
- `sentencepiece==0.2.1`
- `Pillow==11.3.0`
- `PyYAML==6.0.3`
- `tqdm==4.67.3`

`llamafactory` install mode:

- editable install from `/root/VIAL/LLaMA-Factory`

## Why These Versions Matter

There are two important compatibility points that were required to make the current setup work.

### 1. `verl` must not keep the newer incompatible `transformers` build

A previous `verl` state had:

- `transformers==5.5.4`

That caused `vllm==0.11.0` tokenizer initialization to fail for `Qwen3-VL` with:

- missing `all_special_tokens_extended`
- `Qwen2Tokenizer` being loaded instead of `Qwen2TokenizerFast`

The working fix was to align `verl` to:

- `transformers==4.57.6`
- `tokenizers==0.22.2`

### 2. `Qwen3-VL` posterior sampling required native Qwen3-VL input formatting

The working repo state now uses:

- native `processor.apply_chat_template(...)`
- vLLM inputs shaped as `prompt` plus raw `PIL.Image`
- native tokenizer `eos_token_id`

This replaced an older path that mixed:

- `prompt_token_ids`
- `llamafactory` `qwen2_vl` `mm_plugin`

That older path triggered `mrope/triton` device-side asserts under `vllm`.

## Rebuild Steps

## 1. Create the `verl` environment

If you are starting from zero, create the env first.

Example:

```bash
conda create -y -p /autodl-fs/data/envs/verl python=3.12
```

Then install the current working package set.

Minimum command that reflects the validated state:

```bash
/autodl-fs/data/envs/verl/bin/pip install \
  "torch==2.8.0" \
  "torchvision" \
  "torchaudio" \
  "vllm==0.11.0" \
  "transformers==4.57.6" \
  "tokenizers==0.22.2" \
  "datasets==4.8.4" \
  "pyarrow==23.0.1" \
  "accelerate==1.13.0" \
  "peft==0.19.0" \
  "trl==1.1.0" \
  "omegaconf==2.3.0" \
  "huggingface_hub==0.36.2" \
  "numpy==2.2.6" \
  "jinja2==3.1.6" \
  "sentencepiece==0.2.1" \
  "pillow==12.2.0" \
  "pyyaml==6.0.3" \
  "tqdm==4.67.3"
```

Notes:

- This list is intentionally explicit because `vllm` alone was not enough for this repo.
- `breakhis_vlm.py` and the current posterior sampling path indirectly need `accelerate`, `peft`, `trl`, and `omegaconf` available in `verl`.
- Keep `transformers==4.57.6` in `verl`. Do not let it drift to `5.x` for this workflow.

## 2. Create the `llama_factory_qwen3vl` environment

Create the env:

```bash
conda create -y -p /autodl-fs/data/envs/llama_factory_qwen3vl python=3.12
```

Install the currently validated package set:

```bash
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/pip install \
  "torch==2.7.0" \
  "torchvision" \
  "torchaudio" \
  "transformers==4.57.6" \
  "tokenizers==0.22.2" \
  "deepspeed==0.16.9" \
  "datasets==4.8.4" \
  "pyarrow==23.0.1" \
  "accelerate==1.7.0" \
  "peft==0.15.2" \
  "trl==0.9.6" \
  "omegaconf==2.3.0" \
  "huggingface_hub==0.36.2" \
  "numpy==1.26.4" \
  "jinja2==3.1.6" \
  "sentencepiece==0.2.1" \
  "pillow==11.3.0" \
  "pyyaml==6.0.3" \
  "tqdm==4.67.3"
```

Then install repo-local `LLaMA-Factory` editable:

```bash
cd /root/VIAL/LLaMA-Factory
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/pip install -e .
```

After that, verify:

```bash
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/pip show llamafactory
```

Expected important line:

```text
Editable project location: /root/VIAL/LLaMA-Factory
```

## 3. Prepare the local Qwen3-VL model

The repo currently expects the model to already exist at:

- `/root/VIAL/models/Qwen3-VL-2B-Thinking`

Important validated model properties from local config:

- `model_type: qwen3_vl`
- `processor_class: Qwen3VLProcessor`
- `eos_token_id: 151645`
- native chat template present in `tokenizer_config.json`

Required local files include:

- `config.json`
- `tokenizer_config.json`
- `preprocessor_config.json`
- `generation_config.json`
- model weights such as `model.safetensors`

## 4. Use these runtime executables

Sampling:

- `SKYTHOUGHT_PYTHON=/autodl-fs/data/envs/verl/bin/python`

Training/logp/GML:

- `LLAMA_FACTORY_PYTHON=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python`
- `LLAMA_FACTORY_TORCHRUN=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun`
- `LLAMA_FACTORY_DEEPSPEED=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed`

## 5. Export the cache and runtime paths

Recommended runtime exports:

```bash
export LLAMA_FACTORY_PYTHON=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python
export LLAMA_FACTORY_TORCHRUN=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun
export LLAMA_FACTORY_DEEPSPEED=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed
export SKYTHOUGHT_PYTHON=/autodl-fs/data/envs/verl/bin/python

export AUTODL_DATA_ROOT=/autodl-fs/data
export AUTODL_OUTPUT_ROOT=/autodl-fs/data/output
export RUNTIME_CACHE_ROOT=/autodl-fs/data/output/.cache
export XDG_CACHE_HOME=/autodl-fs/data/output/.cache
export HF_HOME=/autodl-fs/data/output/.cache/huggingface
export HF_DATASETS_CACHE=/autodl-fs/data/output/.cache/huggingface/datasets
export HUGGINGFACE_HUB_CACHE=/autodl-fs/data/output/.cache/huggingface/hub
export TRANSFORMERS_CACHE=/autodl-fs/data/output/.cache/huggingface/transformers
export MPLCONFIGDIR=/autodl-fs/data/output/.cache/matplotlib
export TORCH_EXTENSIONS_DIR=/autodl-fs/data/output/.cache/torch_extensions
export TRITON_CACHE_DIR=/autodl-fs/data/output/.cache/triton
```

## 6. Version-check behavior

The current repo still imports `LLaMA-Factory` modules from code paths that can trigger `LLaMA-Factory` version guards.

For this workflow, the repo is currently using:

```bash
export DISABLE_VERSION_CHECK=1
```

Reason:

- the working `Qwen3-VL` stack uses `transformers==4.57.6`
- the current `LLaMA-Factory` version guard in repo is narrower than what this workflow actually needs

## 7. Validation Commands

### Validate `verl`

```bash
/autodl-fs/data/envs/verl/bin/python - <<'PY'
from transformers import AutoTokenizer
import transformers, tokenizers, vllm
print(transformers.__version__)
print(tokenizers.__version__)
print(vllm.__version__)
tok = AutoTokenizer.from_pretrained('/root/VIAL/models/Qwen3-VL-2B-Thinking', trust_remote_code=True)
print(type(tok).__name__)
print(hasattr(tok, 'all_special_tokens_extended'))
print(tok.eos_token, tok.eos_token_id)
PY
```

Expected:

- `transformers 4.57.6`
- `tokenizers 0.22.2`
- `vllm 0.11.0`
- `Qwen2TokenizerFast`
- `True`
- `<|im_end|> 151645`

### Validate `llama_factory_qwen3vl`

```bash
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python - <<'PY'
import transformers, tokenizers, deepspeed
print(transformers.__version__)
print(tokenizers.__version__)
print(deepspeed.__version__)
PY
```

Expected:

- `4.57.6`
- `0.22.2`
- `0.16.9`

## 8. Validated Smoke-Test Command

Current repo helper:

- `/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh`

Current default behavior of that script:

- all generated outputs go under `/autodl-fs/data`
- posterior sampling uses `vllm`
- `POSTERIOR_SAMPLE_ENFORCE_EAGER=0` by default

Run:

```bash
bash /root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh
```

## 9. Known Working Runtime Interpretation

At the current validated state:

- `Qwen3-VL` native processor/tokenizer are used for posterior sampling
- posterior `vllm` input uses native `prompt` plus raw `PIL.Image`
- the older `prompt_token_ids + llamafactory mm_plugin regularize_images` path should not be reused for this workflow

## 10. Summary

If you want to reproduce the currently working setup, the most important constraints are:

- use two separate envs instead of one
- keep `verl` on `vllm==0.11.0` with `transformers==4.57.6`
- keep `llama_factory_qwen3vl` on `transformers==4.57.6` and editable `llamafactory==0.9.4.dev0`
- keep the local model at `/root/VIAL/models/Qwen3-VL-2B-Thinking`
- keep `DISABLE_VERSION_CHECK=1`
- use the current repo code path that feeds `vllm` with native `prompt + PIL.Image`
