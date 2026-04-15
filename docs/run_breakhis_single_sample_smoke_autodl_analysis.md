# `run-breakhis-single-sample-smoke-autodl.sh` 单样本 Smoke 流程详细说明

本文档参考 [`docs/variational_reasoning_gml_4096_autodl_analysis.md`](/root/VIAL/docs/variational_reasoning_gml_4096_autodl_analysis.md:1) 的写法，专门说明：

1. `variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh` 到底做了什么。
2. 它调用了哪些下游脚本。
3. 输入、输出、默认路径和可修改变量分别是什么。
4. 如果要在新环境里复用它，哪些位置最需要改。

这个脚本的定位不是正式训练，而是为当前 `BreaKHis + Qwen3-VL + variational_reasoning` 工作流提供一个 **1-sample 端到端验证入口**。

---

## 1. 一句话结论

[`variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh`](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:1) 是当前 BreakHis/Qwen3-VL 流程的 **最小可运行入口**。它本身不直接实现 posterior sample、logp scoring 或 GML 构建，而是：

- 显式指定 `verl` 和 `llama_factory_qwen3vl` 两套环境
- 从原始 BreakHis 数据中抽取 1 条样本，构造成 smoke 数据集
- 把所有数据、输出、模型路径统一定向到 `/autodl-fs/data`
- 关闭训练阶段，只保留：
  - posterior sampling
  - initial-model logp
  - posterior-model logp
  - build GML
- 最终把执行交给 [`run-local-0.6b-gml-smoke.sh`](/root/VIAL/variational_reasoning/run-local-0.6b-gml-smoke.sh:1)，再由它转发到 [`run-local-0.6b-gml-pipeline.sh`](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:1)

---

## 2. 顶层入口脚本做了什么

目标脚本：

- [run-breakhis-single-sample-smoke-autodl.sh](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:1)

### 2.1 它的核心职责

这个脚本主要完成两件事：

1. 准备单样本 smoke 数据集
2. 调用 smoke pipeline 进行 posterior sample -> logp -> GML 的最小链路验证

### 2.2 它的执行顺序

脚本主体只有两个明确阶段：

1. `create_breakhis_smoke_dataset.py`
2. `run-local-0.6b-gml-smoke.sh`

对应代码位置：

- [run-breakhis-single-sample-smoke-autodl.sh:70](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:70)
- [run-breakhis-single-sample-smoke-autodl.sh:76](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:76)

它最后还会打印三条关键信息：

- `smoke_dataset=...`
- `artifacts_root=...`
- `final_mix=...`

对应位置：

- [run-breakhis-single-sample-smoke-autodl.sh:100](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:100)

---

## 3. 脚本顶部变量分区

这个脚本已经按“便于修改”的方式把关键配置分组放在顶部。

### 3.1 环境解释器路径

对应位置：

- [run-breakhis-single-sample-smoke-autodl.sh:10](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:10)

默认值：

```bash
LLAMA_FACTORY_PYTHON=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python
LLAMA_FACTORY_TORCHRUN=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun
LLAMA_FACTORY_DEEPSPEED=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed
SKYTHOUGHT_PYTHON=/autodl-fs/data/envs/verl/bin/python
```

含义：

- `verl` 环境负责 posterior sampling
- `llama_factory_qwen3vl` 环境负责 logp、GML，以及后续正式训练

### 3.2 原始数据 / 模型 / prompt 配置

对应位置：

- [run-breakhis-single-sample-smoke-autodl.sh:16](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:16)

默认值：

```bash
RAW_BREAKHIS_ROOT=/autodl-fs/data/BreakHis_data
BASE_MODEL_PATH=/root/VIAL/models/Qwen3-VL-2B-Thinking
TASK_CONFIG_PATH=/root/VIAL/variational_reasoning/breakhis_task_config.yaml
```

含义：

- `RAW_BREAKHIS_ROOT`：原始 BreaKHis 图像根目录
- `BASE_MODEL_PATH`：posterior / initial / final 默认共用的基础模型
- `TASK_CONFIG_PATH`：当前 prompt 与任务配置文件

### 3.3 数据与输出路径

对应位置：

- [run-breakhis-single-sample-smoke-autodl.sh:21](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:21)

默认值：

```bash
AUTODL_DATA_ROOT=/autodl-fs/data
AUTODL_OUTPUT_ROOT=/autodl-fs/data/output
RUNTIME_CACHE_ROOT=/autodl-fs/data/output/.cache

SMOKE_DATASET_PATH=/autodl-fs/data/datasets/breakhis_variational_posterior_smoke_1
ARTIFACT_ROOT=/autodl-fs/data/output/artifacts/variational_reasoning_smoke
FINAL_MIX_PATH=/autodl-fs/data/datasets/_smoke_variational_posterior_0.6b-GML-mix
```

这部分决定了 smoke run 的所有产物位置。

### 3.4 运行时行为

对应位置：

- [run-breakhis-single-sample-smoke-autodl.sh:29](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:29)

默认值：

```bash
INITIAL_MODEL_PATH=${BASE_MODEL_PATH}
POSTERIOR_MODEL_PATH=${BASE_MODEL_PATH}
POSTERIOR_SAMPLE_ENFORCE_EAGER=0
POSTERIOR_SAMPLE_BACKEND=vllm
SEEDS=0
SPLIT_IDS=0
```

含义：

- smoke 默认只跑 1 个 seed / 1 个 split
- posterior sampling 默认走 `vllm`
- 当前默认关闭 `eager mode`
- `INITIAL_MODEL_PATH` 和 `POSTERIOR_MODEL_PATH` 默认都直接指向同一个基模型，用于最小可运行验证

---

## 4. 第一步：构造 1-sample smoke 数据集

调用脚本：

- [create_breakhis_smoke_dataset.py](/root/VIAL/variational_reasoning/create_breakhis_smoke_dataset.py:1)

启动位置：

- [run-breakhis-single-sample-smoke-autodl.sh:71](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:71)

### 4.1 输入

- 原始图像根目录：`RAW_BREAKHIS_ROOT`
- 输出目录：`SMOKE_DATASET_PATH`
- 样本数：固定 `--max_samples 1`

### 4.2 它怎么找图像

它会从：

- `${raw_root}/histology_slides/breast`

下面扫描：

- `*/*/*/*/*/*.png`

对应代码：

- [create_breakhis_smoke_dataset.py:15](/root/VIAL/variational_reasoning/create_breakhis_smoke_dataset.py:15)

也就是说它默认假设 BreakHis 目录结构仍然是：

- `binary_label / SOB / subtype / patient / magnification / image.png`

### 4.3 它构造了哪些字段

每条样本会写入这些核心字段：

- `sample_id`
- `prompt_idx`
- `image_path`
- `images`
- `messages`
- `binary_label`
- `subtype_label`
- `magnification`
- `source_split`
- `patient_or_core_id`

对应代码：

- [create_breakhis_smoke_dataset.py:19](/root/VIAL/variational_reasoning/create_breakhis_smoke_dataset.py:19)

这一步很重要，因为后续 prompt 构造已经会使用：

- `binary_label`
- `subtype_label`
- `magnification`
- `sample_id`

### 4.4 输出

它会在 `SMOKE_DATASET_PATH` 下写一个本地 parquet 数据集，并在其父目录下维护：

- `dataset_info.json`

对应逻辑：

- [create_breakhis_smoke_dataset.py:37](/root/VIAL/variational_reasoning/create_breakhis_smoke_dataset.py:37)
- [create_breakhis_smoke_dataset.py:44](/root/VIAL/variational_reasoning/create_breakhis_smoke_dataset.py:44)

---

## 5. 第二步：转发到 smoke pipeline

调用脚本：

- [run-local-0.6b-gml-smoke.sh](/root/VIAL/variational_reasoning/run-local-0.6b-gml-smoke.sh:1)

### 5.1 这一层做了什么

`run-local-0.6b-gml-smoke.sh` 只是一个薄包装层。它固定：

```bash
SMOKE_MODE=1
MAX_SAMPLES=1
RUN_INITIAL_TRAIN=0
RUN_POSTERIOR_TRAIN=0
RUN_POSTERIOR_SAMPLE=1
RUN_INITIAL_LOGP=1
RUN_POSTERIOR_LOGP=1
RUN_BUILD_GML=1
RUN_FINAL_TRAIN=0
```

对应位置：

- [run-local-0.6b-gml-smoke.sh:8](/root/VIAL/variational_reasoning/run-local-0.6b-gml-smoke.sh:8)

一句话说，这一层明确了 smoke 的含义：

- 不训练初始模型
- 不训练 posterior 模型
- 不训练 final 模型
- 只验证数据准备、采样、打分、GML 构建链路

### 5.2 入口脚本传递了哪些关键变量

在调用 pipeline 时，`run-breakhis-single-sample-smoke-autodl.sh` 会把：

- `POSTERIOR_TRAIN_DATASET_PATH`
- `INITIAL_TRAIN_DATASET_PATH`
- `POSTERIOR_SAMPLE_DATASET_PATH`
- `BESPOKE_REFORMATTED_PATH`

全部统一指向：

- `SMOKE_DATASET_PATH`

对应代码：

- [run-breakhis-single-sample-smoke-autodl.sh:82](/root/VIAL/variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh:82)

这样做的目的不是“真的训练”，而是为了绕过 pipeline 对训练数据路径的前置检查，并保证后续 logp/GML 阶段都引用同一份单样本数据。

---

## 6. 实际执行的阶段顺序

在当前默认配置下，这个 smoke 脚本会实际执行以下阶段：

1. 创建 1 条 smoke 数据集
2. posterior sampling
3. initial-model logp scoring
4. posterior-model logp scoring
5. build local GML dataset

不会执行：

- initial training
- posterior training
- final training

### 6.1 posterior sampling

posterior 采样包装脚本：

- [run_vllm_posterior_batch.sh](/root/VIAL/variational_reasoning/run_vllm_posterior_batch.sh:1)

核心脚本：

- [sample_from_variational_posterior.py](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:1)

当前 smoke 默认：

- `POSTERIOR_SAMPLE_BACKEND=vllm`
- `POSTERIOR_SAMPLE_ENFORCE_EAGER=0`

而且这条 `vllm` 路径已经改成 **Qwen3-VL 原生输入风格**，即：

- 用 `processor.apply_chat_template(...)` 生成 prompt
- 给 `vllm` 传入：
  - `prompt`
  - `multi_modal_data={"image": PIL.Image}`

而不是旧的：

- `prompt_token_ids`
- 手工 regularized image tensors

这也是当前 `Qwen3-VL-2B-Thinking` 能在 `vllm` 下稳定跑通的关键改动。

### 6.2 initial-model logp

调用脚本：

- [estimate_logp_initial_reasoning_model.py](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:1)

执行环境：

- `LLAMA_FACTORY_PYTHON`
- `LLAMA_FACTORY_DEEPSPEED`

输入：

- posterior sample 结果目录
- 初始模型路径
- smoke 数据集路径

输出：

- `${ARTIFACT_ROOT}/Qwen3-VL-2B-Thinking-0-initial_logps`

### 6.3 posterior-model logp

调用脚本：

- [estimate_logp_variational_posterior.py](/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py:1)

执行环境：

- `LLAMA_FACTORY_PYTHON`
- `LLAMA_FACTORY_DEEPSPEED`

输出：

- `${ARTIFACT_ROOT}/Qwen3-VL-2B-Thinking-0-posterior_logps`

### 6.4 build GML

最终会调用 GML 数据构建逻辑，把 posterior sample、initial logp、posterior logp 汇总成一个本地训练集。

默认输出：

- `/autodl-fs/data/datasets/_smoke_variational_posterior_0.6b-GML-mix`

---

## 7. 当前默认产物路径

如果不改任何变量，当前 smoke run 的关键产物是：

### 7.1 数据集

- smoke 输入数据集：
  - `/autodl-fs/data/datasets/breakhis_variational_posterior_smoke_1`
- 最终 GML 数据集：
  - `/autodl-fs/data/datasets/_smoke_variational_posterior_0.6b-GML-mix`

### 7.2 中间 artifacts

- posterior samples：
  - `/autodl-fs/data/output/artifacts/variational_reasoning_smoke/Qwen3-VL-2B-Thinking-0`
- initial logps：
  - `/autodl-fs/data/output/artifacts/variational_reasoning_smoke/Qwen3-VL-2B-Thinking-0-initial_logps`
- posterior logps：
  - `/autodl-fs/data/output/artifacts/variational_reasoning_smoke/Qwen3-VL-2B-Thinking-0-posterior_logps`

### 7.3 cache

- `vllm` / torch compile cache：
  - `/autodl-fs/data/output/.cache`

---

## 8. 它不做什么

这个 smoke 脚本不会：

- 训练 posterior model
- 训练 final reasoning model
- 自动扩展到多 seed / 多 split / 多样本正式实验
- 自动帮你切换到 full pipeline

所以它的用途非常明确：

- 检查数据路径是否正确
- 检查 prompt 配置是否可用
- 检查 `vllm + Qwen3-VL` posterior 采样是否能跑
- 检查 logp 脚本是否能读 posterior artifacts
- 检查 GML 构建是否成功

---

## 9. 最常需要修改的地方

如果你在一个新环境里复用这个脚本，最常改的是这几组变量：

### 9.1 原始数据路径

```bash
RAW_BREAKHIS_ROOT=/your/path/BreakHis_data
```

### 9.2 模型路径

```bash
BASE_MODEL_PATH=/your/path/Qwen3-VL-2B-Thinking
INITIAL_MODEL_PATH=/your/path/Qwen3-VL-2B-Thinking
POSTERIOR_MODEL_PATH=/your/path/Qwen3-VL-2B-Thinking
```

### 9.3 输出路径

```bash
AUTODL_DATA_ROOT=/your/data/root
AUTODL_OUTPUT_ROOT=/your/output/root
SMOKE_DATASET_PATH=/your/data/root/datasets/breakhis_variational_posterior_smoke_1
ARTIFACT_ROOT=/your/output/root/artifacts/variational_reasoning_smoke
FINAL_MIX_PATH=/your/data/root/datasets/_smoke_variational_posterior_0.6b-GML-mix
```

### 9.4 prompt 配置

```bash
TASK_CONFIG_PATH=/your/path/breakhis_task_config.yaml
```

### 9.5 posterior 采样行为

```bash
POSTERIOR_SAMPLE_BACKEND=vllm
POSTERIOR_SAMPLE_ENFORCE_EAGER=0
```

---

## 10. 推荐理解方式

你可以把这个脚本理解成：

- 一个 **单样本数据构造器**
- 加一个 **最小变分链路验证入口**

它不是为了产出最终模型，而是为了尽早暴露下面这类问题：

- 原始数据路径不对
- 模型路径不对
- `vllm` 与 `Qwen3-VL` 输入方式不兼容
- `datasets` 版本不一致导致 artifacts 读不回来
- prompt 配置字段和数据集字段对不上
- logp / GML 阶段接口不一致

因此在正式跑 full train 之前，这个脚本应该始终是第一道验证关。

---

## 11. 一句话使用建议

- 要验证当前环境、路径、prompt、posterior sample、logp、GML 是否打通：用 `run-breakhis-single-sample-smoke-autodl.sh`
- 要进入正式 posterior / final training：再切到 `run-breakhis-full-train-autodl.sh`
