# VIAL---Gay Master

本仓库当前主要围绕 BreaKHis 病理图像数据集、Qwen3-VL、多环境训练/采样配置，以及 variational reasoning 流程改造进行开发和记录。

## 文档说明

`docs/` 目录中的文档主要分为数据集、医学知识、提示词设计、环境配置和运行流程分析几类：

- `docs/breakhis_dataset_analysis.md`：BreaKHis 数据集详细解析，包含本地数据统计、目录结构、标签层级、patient/slide 级切分建议、数据泄漏风险和工程开发建议。
- `docs/medical_pro.md`：乳腺肿瘤病理分类的医学背景说明，介绍良恶性边界、BreaKHis 中各病理子类的形态学特征，以及面向计算病理任务的诊断思路。
- `docs/prompt.md`：Qwen3-VL/BreaKHis 任务的提示词构建笔记，记录 variational posterior、策略模型、输出格式和医学化 prompt 重构方向。
- `docs/qwen3_vl_env_mapping.md`：当前 Qwen3-VL 流程的环境分工说明，明确 vLLM 采样环境和 LLaMA-Factory 训练/logp/GML 环境的用途。
- `docs/qwen3_vl_env_rebuild_from_scratch.md`：从零重建 AutoDL 上 Qwen3-VL 工作环境的步骤，包含环境路径、关键包版本、验证命令和 smoke test 命令。
- `docs/qwen3_vl_path_configuration.md`：说明如何修改 smoke 和 full-train 两个入口脚本中的数据路径、模型路径和输出路径。
- `docs/run_breakhis_single_sample_smoke_autodl_analysis.md`：单样本 smoke 脚本的详细说明，解释它如何创建 1-sample 数据集，并执行 posterior sampling、logp scoring 和 GML 构建。
- `docs/variational_reasoning_gml_4096_autodl_analysis.md`：原 0.6B GML 4096 AutoDL 流程分析，并说明将文本推理流程改造成 BreakHis/VLM 工作流时需要关注的耦合点和修改范围。

## 当前工作环境

当前工作目录：

```text
/root/VIAL
```

当前 shell 默认 Python 常见解析路径：

```text
/root/miniconda3/bin/python
```

这个默认 Python 不代表已经处于 BreaKHis `Qwen3-VL` 流程所需环境中。运行当前流程时应显式使用下面两套环境。

## 推荐环境

### vLLM 采样环境

路径：

```text
/autodl-fs/data/envs/verl
```

主要解释器：

```text
/autodl-fs/data/envs/verl/bin/python
```

用于：

- posterior sampling
- `variational_reasoning/run_vllm_posterior_batch.sh`
- `variational_reasoning/sample_from_variational_posterior.py`

当前状态：

- `vllm==0.11.0`

### LLaMA-Factory 训练环境

路径：

```text
/autodl-fs/data/envs/llama_factory_qwen3vl
```

主要命令：

```text
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun
/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed
```

用于：

- posterior training
- initial logp scoring
- posterior logp scoring
- GML building
- final training

当前状态：

- `llamafactory==0.9.4.dev0`
- `transformers==4.57.6`
- `tokenizers==0.22.2`
- `torch==2.7.0`
- `deepspeed==0.16.9`
- 支持 `qwen3_vl`

## 旧环境说明

以下环境仍然存在，但不应作为当前 `Qwen3-VL` BreaKHis 流程的默认环境：

- `base`：`/root/miniconda3`
- `llama_factory`：`/root/miniconda3/envs/llama_factory`
- `skythought`：`/root/miniconda3/envs/skythought`

主要原因是旧的 `llama_factory` 环境曾使用 `transformers==4.52.4`，不能识别 `qwen3_vl` 架构。当前流程应使用 `/autodl-fs/data/envs/verl` 和 `/autodl-fs/data/envs/llama_factory_qwen3vl`。

## 数据集路径

主要原始数据路径：

```text
/autodl-fs/data/BreakHis_data
```

单样本 smoke 数据集路径：

```text
/autodl-fs/data/datasets/breakhis_variational_posterior_smoke_1
```

smoke 数据集用于在正式运行大规模任务前做 1-sample 端到端验证。

## 运行入口

当前 BreaKHis `Qwen3-VL` 工作流主要使用两个入口脚本：

- `variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh`：单样本 smoke 验证入口。
- `variational_reasoning/run-breakhis-full-train-autodl.sh`：完整训练流程入口。

这两个脚本默认对齐到以下环境变量：

```bash
LLAMA_FACTORY_PYTHON=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/python
LLAMA_FACTORY_TORCHRUN=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/torchrun
LLAMA_FACTORY_DEEPSPEED=/autodl-fs/data/envs/llama_factory_qwen3vl/bin/deepspeed
SKYTHOUGHT_PYTHON=/autodl-fs/data/envs/verl/bin/python
```

含义：

- `vllm` 采样通过 `verl` 环境执行。
- 训练、logp scoring、GML 构建和最终训练通过 `llama_factory_qwen3vl` 环境执行。

## 使用建议

正式训练前，建议先运行单样本 smoke 流程：

```bash
bash variational_reasoning/run-breakhis-single-sample-smoke-autodl.sh
```

该脚本会创建 1-sample smoke 数据集，并执行 posterior sampling -> initial logp -> posterior logp -> build GML 的最小链路。

完整流程入口为：

```bash
bash variational_reasoning/run-breakhis-full-train-autodl.sh
```

两个入口脚本都将数据路径、输出路径和模型路径集中放在文件顶部，迁移到新机器或新 AutoDL 工作区时优先修改这些变量。

## 📖 Citation

If you find this code useful, please consider citing our paper:

```bib
@article{zhou2025variationalreasoninglanguagemodels,
      title={Variational Reasoning for Language Models}, 
      author={Xiangxin Zhou and Zichen Liu and Haonan Wang and Chao Du and Min Lin and Chongxuan Li and Liang Wang and Tianyu Pang},
      journal={arXiv preprint arXiv:2509.22637},
      year={2025}
}
```
