# Qwen3-VL Path Configuration Guide

## Purpose

This note explains how to change dataset paths, output paths, and model paths in the two repo launchers:

- `variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh`
- `variational_reasoning/run-breakhis-full-train-autodl.sh`

Both scripts were rewritten so the editable paths are grouped near the top of the file.

## Practical Rule

When moving to a new machine or a new AutoDL workspace, you usually only need to update three categories of paths:

- source dataset paths
- output paths
- model paths

Everything else can usually stay unchanged.

## 1. Smoke Script

File:

- `/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh`

### Paths you will most often change

Raw image dataset path:

- `RAW_BREAKHIS_ROOT`

Base model path:

- `BASE_MODEL_PATH`

Task config path:

- `TASK_CONFIG_PATH`

Generated smoke dataset path:

- `SMOKE_DATASET_PATH`

Intermediate artifact path:

- `ARTIFACT_ROOT`

Final GML mix path:

- `FINAL_MIX_PATH`

### Example

```bash
RAW_BREAKHIS_ROOT=/data/BreakHis_data \
BASE_MODEL_PATH=/models/Qwen3-VL-2B-Thinking \
SMOKE_DATASET_PATH=/data/datasets/breakhis_smoke_1 \
ARTIFACT_ROOT=/data/output/artifacts/vr_smoke \
FINAL_MIX_PATH=/data/datasets/breakhis_smoke_gml_mix \
bash /root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh
```

## 2. Full-Train Script

File:

- `/root/VIAL/variational_reasoning/run-breakhis-full-train-autodl.sh`

### Paths you will most often change

Base model path:

- `BASE_MODEL_PATH`

Task config path:

- `TASK_CONFIG_PATH`

Main training dataset path:

- `TRAIN_DATASET_PATH`

Dataset path used as the base dataset when building GML:

- `GML_DATASET_INPUT_PATH`

Intermediate artifact path:

- `ARTIFACT_ROOT`

Posterior model output path:

- `POSTERIOR_MODEL_PATH`

Final GML mix dataset path:

- `FINAL_MIX_PATH`

Final model output path:

- `FINAL_MODEL_PATH`

### Example

```bash
BASE_MODEL_PATH=/data/models/Qwen3-VL-2B-Thinking \
TRAIN_DATASET_PATH=/data/datasets/breakhis_variational_posterior \
GML_DATASET_INPUT_PATH=/data/datasets/breakhis_variational_posterior \
ARTIFACT_ROOT=/data/output/artifacts/vr_full \
POSTERIOR_MODEL_PATH=/data/output/Variational-Posterior-Qwen3-VL-2B \
FINAL_MIX_PATH=/data/datasets/breakhis_variational_gml_mix \
FINAL_MODEL_PATH=/data/output/Variational-Reasoning-Qwen3-VL-2B-GML \
bash /root/VIAL/variational_reasoning/run-breakhis-full-train-autodl.sh
```

## 3. Which Variables Matter In A New Environment

If you copy the repo to a new machine, this is the minimal checklist.

### Dataset addresses

If you want to run smoke data creation from raw images:

- set `RAW_BREAKHIS_ROOT`

If you already have a prepared parquet dataset for training:

- set `TRAIN_DATASET_PATH`
- set `GML_DATASET_INPUT_PATH`

### Output addresses

Set:

- `AUTODL_OUTPUT_ROOT`
- `ARTIFACT_ROOT`
- `FINAL_MIX_PATH`
- `POSTERIOR_MODEL_PATH`
- `FINAL_MODEL_PATH`

### Model addresses

Set:

- `BASE_MODEL_PATH`
- optionally `INITIAL_MODEL_PATH`
- optionally `POSTERIOR_MODEL_PATH` if you want to resume from an existing trained posterior model path instead of writing a new one

## 4. Recommended Directory Layout

A practical layout is:

```text
/autodl-fs/data/
  datasets/
    breakhis_variational_posterior/
    breakhis_variational_gml_mix/
  output/
    artifacts/
    Variational-Posterior-Qwen3-VL-2B/
    Variational-Reasoning-Qwen3-VL-2B-GML/
/models/
  Qwen3-VL-2B-Thinking/
```

## 5. Environment Executables

Both launchers also expose the executable paths near the top.

Most users only need to change them if the envs live somewhere else.

Sampling env:

- `SKYTHOUGHT_PYTHON`

Training/logp/GML env:

- `LLAMA_FACTORY_PYTHON`
- `LLAMA_FACTORY_TORCHRUN`
- `LLAMA_FACTORY_DEEPSPEED`

## 6. Suggested Workflow

### Smoke test first

```bash
bash /root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh
```

### Then full run

```bash
bash /root/VIAL/variational_reasoning/run-breakhis-full-train-autodl.sh
```

## 7. Overriding Without Editing Files

You do not need to edit the scripts directly.

You can override values inline:

```bash
TRAIN_DATASET_PATH=/new/data/train_dataset \
ARTIFACT_ROOT=/new/output/artifacts \
BASE_MODEL_PATH=/new/models/Qwen3-VL-2B-Thinking \
bash /root/VIAL/variational_reasoning/run-breakhis-full-train-autodl.sh
```

That is usually the cleanest way to adapt the scripts to a new environment.
