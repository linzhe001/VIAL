# `run-local-0.6b-gml-4096-autodl.sh` 全流程详细分析与 BreakHis/VLM 改造指南

本文档面向后续改造 `variational_reasoning/run-local-0.6b-gml-4096-autodl.sh` 整个流程，重点回答 4 个问题：

1. 当前完整流程到底做了什么。
2. 每一步的输入、输出、依赖关系是什么。
3. 现有实现里哪些假设与 BreakHis + VLM 任务强冲突。
4. 后续为了实现你的计划，哪些文件必须修改，以及大致应该怎么改。

你的目标不是复现实验，而是把当前面向“文本推理”的变分训练链条改造成面向“乳腺病理图像分类”的 VLM 工作流，因此要先把现有系统的耦合点看清楚。

---

## 1. 一句话结论

`variational_reasoning/run-local-0.6b-gml-4096-autodl.sh` 是当前 `0.6B + GML + 4096` 实验的**完整 AutoDL 入口**，它本身不包含业务逻辑，而是：

- 设定一组固定的环境变量和默认路径
- 开启 `FAST_MODE=1`
- 约束样本数到 `4096`
- 指向一组固定的训练数据、模型输出目录和 artifact 目录
- 最终把所有事情交给 `variational_reasoning/run-local-0.6b-gml-pipeline.sh`

真正的完整执行逻辑都在 `run-local-0.6b-gml-pipeline.sh` 里。

---

## 2. 顶层入口脚本做了什么

目标脚本：

- [run-local-0.6b-gml-4096-autodl.sh](/root/VIAL/variational_reasoning/run-local-0.6b-gml-4096-autodl.sh:1)

### 2.1 它的作用

这个脚本主要完成两件事：

1. 读取 AutoDL 环境和默认路径
2. 把固定参数传给主 pipeline

关键代码在：

- [run-local-0.6b-gml-4096-autodl.sh:19](/root/VIAL/variational_reasoning/run-local-0.6b-gml-4096-autodl.sh:19) 到 [51](/root/VIAL/variational_reasoning/run-local-0.6b-gml-4096-autodl.sh:51)

它固定了这些关键值：

- `FAST_MODE=1`
- `MAX_SAMPLES=4096`
- `SEEDS=0 1 2 3`
- `SPLIT_IDS=0 1 2 3`
- `TRAIN_MAX_SAMPLES=4096`
- `TRAIN_CUTOFF_LEN=4096`
- `POSTERIOR_SAMPLE_MAX_TOKENS=4096`
- `POSTERIOR_SAMPLE_BACKEND=auto`
- `INITIAL_TRAIN_DATASET_NAME=Bespoke-Stratos-17k-Reasoning-4096`
- `POSTERIOR_TRAIN_DATASET_NAME=Bespoke-Stratos-17k-Train-Posterior-PB-4096`
- `BESPOKE_REFORMATTED_PATH=/root/autodl-fs/Bespoke-Stratos-17k-Reformatted-4096`
- `INITIAL_MODEL_PATH=/root/autodl-fs/output/Initial-Reasoning-0.6B-4096`
- `POSTERIOR_MODEL_PATH=/root/autodl-fs/output/Variational-Posterior-0.6B-4096`
- `FINAL_MODEL_PATH=/root/autodl-fs/output/Variational-Reasoning-0.6B-GML-4096`
- `FINAL_MIX_PATH=/root/autodl-fs/output/Variational-Posterior-0.6B-GML-mix-4096`
- `ARTIFACT_ROOT=/root/autodl-fs/output/artifacts/variational_reasoning_4096`

然后它调用：

- [run-local-0.6b-gml-pipeline.sh](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:1)

最后如果不是 `STATUS_ONLY=1`，并且 `LOCAL_SHUTDOWN_ENABLED=1`，它会执行关机：

- [run-local-0.6b-gml-4096-autodl.sh:53](/root/VIAL/variational_reasoning/run-local-0.6b-gml-4096-autodl.sh:53)

### 2.2 它不做什么

这个入口脚本不直接：

- 训练模型
- 采样
- 计算 log probability
- 构建 GML 数据

它只是调度器外壳。

---

## 3. 主 pipeline 的真实阶段顺序

主调度脚本：

- [run-local-0.6b-gml-pipeline.sh](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:1)

真正的阶段执行代码在：

- [run-local-0.6b-gml-pipeline.sh:614](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:614) 到 [726](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:726)

当前完整入口会默认跑以下阶段：

1. 初始推理模型训练 `RUN_INITIAL_TRAIN`
2. variational posterior 训练 `RUN_POSTERIOR_TRAIN`
3. posterior 采样 `RUN_POSTERIOR_SAMPLE`
4. 用初始模型对 posterior sample 打分 `RUN_INITIAL_LOGP`
5. 用 posterior 模型对 posterior sample 打分 `RUN_POSTERIOR_LOGP`
6. 构建 GML 训练集 `RUN_BUILD_GML`
7. 训练最终 reasoning 模型 `RUN_FINAL_TRAIN`

### 3.1 状态判断逻辑

脚本通过以下几个检查函数判断当前进度：

- `has_model_dir()`：模型目录下是否有 `model.safetensors`
- `is_complete_dataset_dir()`：数据目录下是否有 `dataset_dict.json` 和 `train/state.json`
- `has_parquet_dataset()`：目录下是否有 `data/*.parquet`

对应位置：

- [run-local-0.6b-gml-pipeline.sh:297](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:297)
- [run-local-0.6b-gml-pipeline.sh:302](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:302)
- [run-local-0.6b-gml-pipeline.sh:307](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:307)

阶段状态打印逻辑在：

- [run-local-0.6b-gml-pipeline.sh:360](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:360)

### 3.2 `FAST_MODE=1` 的实际意义

这个流程当前不是 full-run，而是一个“快速版固定规模实验”：

- 模型输出路径带 `-4096`
- `MAX_SAMPLES=4096`
- `TRAIN_MAX_SAMPLES=4096`
- `TRAIN_CUTOFF_LEN=4096`

对应位置：

- [run-local-0.6b-gml-pipeline.sh:81](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:81)
- [run-local-0.6b-gml-pipeline.sh:135](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:135)

所以你现在分析和改造的对象，本质上是：

- 一个面向 `Bespoke-Stratos` 的缩小版变分训练链
- 并不是通用多模态训练框架

---

## 4. 当前完整流程的阶段解析

## 4.1 阶段 1：训练初始推理模型

调度位置：

- [run-local-0.6b-gml-pipeline.sh:614](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:614)

启动脚本：

- [train_initial_reasoning_model/launch-local-0.6b.sh](/root/VIAL/LLaMA-Factory/variational_reasoning/train/train_initial_reasoning_model/launch-local-0.6b.sh:1)

训练配置：

- [initial_reasoning_model.yaml](/root/VIAL/LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml:1)

### 4.1.1 输入

- 基座模型：`BASE_MODEL_PATH`，默认是 `models/Qwen3-0.6B`
- 数据集：`Bespoke-Stratos-17k-Reasoning-4096`
- 数据目录：由 `INITIAL_TRAIN_DATASET_PATH` 反推得到

### 4.1.2 关键机制

在训练前会先计算 `constant_loss_normalizer`：

- [run-local-0.6b-gml-pipeline.sh:585](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:585)
- [run-local-0.6b-gml-pipeline.sh:620](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:620)

这个 normalizer 会作为训练参数传给 LLaMA-Factory：

- [run-local-0.6b-gml-pipeline.sh:623](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:623)

### 4.1.3 输出

- `INITIAL_MODEL_PATH=/root/autodl-fs/output/Initial-Reasoning-0.6B-4096`

### 4.1.4 当前任务假设

这一步默认任务是：

- 纯文本 SFT
- 输入输出都是文本
- 没有图像输入
- 没有分类标签 schema

这与 BreakHis/VLM 任务直接冲突。

---

## 4.2 阶段 2：训练 variational posterior

调度位置：

- [run-local-0.6b-gml-pipeline.sh:637](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:637)

启动脚本：

- [train_variational_posterior/launch-local-0.6b.sh](/root/VIAL/LLaMA-Factory/variational_reasoning/train/train_variational_posterior/launch-local-0.6b.sh:1)

训练配置：

- [variational_posterior.yaml](/root/VIAL/LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml:1)

### 4.2.1 输入

- 同一个文本 base model
- 数据集：`Bespoke-Stratos-17k-Train-Posterior-PB-4096`

### 4.2.2 输出

- `POSTERIOR_MODEL_PATH=/root/autodl-fs/output/Variational-Posterior-0.6B-4096`

### 4.2.3 当前任务假设

这一步仍然是：

- 纯文本 SFT
- 没有图像
- 没有视觉 processor
- 没有多模态 chat template

如果你要换成 VLM，这一步不能只改模型路径，连训练配置和数据格式都要一起改。

---

## 4.3 阶段 3：从 posterior 模型采样

调度位置：

- [run-local-0.6b-gml-pipeline.sh:660](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:660)

包装脚本：

- [run_vllm_posterior_batch.sh](/root/VIAL/variational_reasoning/run_vllm_posterior_batch.sh:1)

核心脚本：

- [sample_from_variational_posterior.py](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:151)

### 4.3.1 当前输入格式

这里的核心假设很简单也很关键：

- 数据集必须包含 `prompt` 列
- 脚本会把所有 `prompt` 拉出来喂给 causal LM

对应代码：

- [sample_from_variational_posterior.py:220](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:220)
- [sample_from_variational_posterior.py:222](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:222)

### 4.3.2 当前输出格式

模型生成结果会追加为：

- `posterior_responses`
- 如果没有 `prompt_idx`，自动补一个 `prompt_idx`

对应代码：

- [sample_from_variational_posterior.py:253](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:253)
- [sample_from_variational_posterior.py:256](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:256)

### 4.3.3 产物目录

每个 seed 一个 dataset 目录：

- `${ARTIFACT_ROOT}/${posterior_model_name}-${seed}`

包装脚本位置：

- [run_vllm_posterior_batch.sh:91](/root/VIAL/variational_reasoning/run_vllm_posterior_batch.sh:91)

### 4.3.4 当前任务假设

这一步要求：

- 模型是 `AutoModelForCausalLM`
- 输入只有文本 prompt
- 输出是自由文本 reasoning response

如果改成 BreakHis：

- 数据输入必须从 `prompt` 变成 `image + prompt`
- 推理脚本必须支持 VLM processor
- 输出应该是结构化分类结果，而不是开放式 reasoning 长文本

---

## 4.4 阶段 4：用初始模型给 posterior sample 打分

调度位置：

- [run-local-0.6b-gml-pipeline.sh:671](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:671)

包装脚本：

- [launch-local-0.6b-estimate-initial-logp.sh](/root/VIAL/variational_reasoning/launch-local-0.6b-estimate-initial-logp.sh:52)

核心脚本：

- [estimate_logp_initial_reasoning_model.py](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:1)

### 4.4.1 它实际上在做什么

这一步不是简单地“给 posterior 输出打个总分”，而是把样本拆成三段：

1. prompt
2. posterior 生成的 think 部分
3. 数据集里的标准 solution 部分

然后分别计算：

- `think_logps`
- `answer_logps`

对应代码：

- prompt 模板构建： [estimate_logp_initial_reasoning_model.py:16](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:16)
- 读取 `question_content`： [estimate_logp_initial_reasoning_model.py:124](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:124)
- 读取 `posterior_responses`： [estimate_logp_initial_reasoning_model.py:125](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:125)
- 读取 `solution_content`： [estimate_logp_initial_reasoning_model.py:126](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:126)
- 输出 `think_logps` / `answer_logps`： [estimate_logp_initial_reasoning_model.py:385](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:385)

### 4.4.2 当前强依赖的数据字段

它依赖两套数据：

posterior sample dataset 里要有：

- `prompt_idx`
- `posterior_responses`

Bespoke reformatted dataset 里要有：

- `question_content`
- `solution_content`

这说明它不是通用 log-prob scorer，而是写死为 Bespoke-Stratos reasoning 数据准备的。

### 4.4.3 对你计划的影响

如果你要“取消 initial reasoning 训练”，这一步也必须一起处理。因为：

- 当前 pipeline 的 GML 分数直接依赖 `think_logps` 和 `answer_logps`
- 没有这一步，第 6 步 `build_data_GML.py` 不能按原逻辑工作

所以“取消初始训练”不是改一个 flag，而是会改动整个评分逻辑。

---

## 4.5 阶段 5：用 posterior 模型给 posterior sample 打分

调度位置：

- [run-local-0.6b-gml-pipeline.sh:683](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:683)

包装脚本：

- [launch-local-0.6b-estimate-posterior-logp.sh](/root/VIAL/variational_reasoning/launch-local-0.6b-estimate-posterior-logp.sh:51)

核心脚本：

- [estimate_logp_variational_posterior.py](/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py:1)

### 4.5.1 当前输入

它读取：

- `prompt`
- `posterior_responses`
- `prompt_idx`

对应代码：

- [estimate_logp_variational_posterior.py:112](/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py:112)
- [estimate_logp_variational_posterior.py:114](/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py:114)

### 4.5.2 当前输出

输出字段：

- `response_logps`

对应代码：

- [estimate_logp_variational_posterior.py:344](/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py:344)

### 4.5.3 对 BreakHis/VLM 改造的影响

如果换成 VLM：

- prompt 不再是纯文本
- log-prob 计算必须处理图像 token
- 纯 `AutoModelForCausalLM` 路线不一定成立

所以这一步也必须重写或至少大改。

---

## 4.6 阶段 6：构建 GML 数据集

调度位置：

- [run-local-0.6b-gml-pipeline.sh:694](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:694)

核心脚本：

- [build_data_GML.py](/root/VIAL/variational_reasoning/build_data_GML.py:86)

### 4.6.1 这一步是当前系统的核心

这一步读取：

- posterior sample 数据
- posterior logp 数据
- initial logp 数据
- Bespoke reformatted 原始数据

然后对每个样本、每个 split 的 posterior response 计算一个分数：

```text
initial_answer_logps.mean() + (initial_think_logps - posterior_logps).mean()
```

对应代码：

- [build_data_GML.py:143](/root/VIAL/variational_reasoning/build_data_GML.py:143)
- [build_data_GML.py:154](/root/VIAL/variational_reasoning/build_data_GML.py:154)
- [build_data_GML.py:159](/root/VIAL/variational_reasoning/build_data_GML.py:159)

然后选出最佳 split 的 think，拼上标准 solution，构成新的训练 response：

- [build_data_GML.py:165](/root/VIAL/variational_reasoning/build_data_GML.py:165)
- [build_data_GML.py:174](/root/VIAL/variational_reasoning/build_data_GML.py:174)
- [build_data_GML.py:181](/root/VIAL/variational_reasoning/build_data_GML.py:181)

### 4.6.2 当前依赖的字段

posterior sample 里必须有：

- `posterior_responses`

posterior logp 里必须有：

- `response_logps`

initial logp 里必须有：

- `think_logps`
- `answer_logps`

Bespoke reformatted 数据里必须有：

- `question_content`
- `think_content`
- `solution_content`

### 4.6.3 它产出的是什么

它最终保存的是一个新的本地 parquet 数据集，字段是：

- `prompt`
- `response`
- `source`

同时还会在 `dataset_info.json` 里注册成 LLaMA-Factory 数据集：

- [build_data_GML.py:55](/root/VIAL/variational_reasoning/build_data_GML.py:55)
- [build_data_GML.py:215](/root/VIAL/variational_reasoning/build_data_GML.py:215)

### 4.6.4 对你计划的影响

这是后续改造最关键的分叉点。

因为你现在的目标任务不是：

- 生成长 think + solution 文本

而是：

- 输入一张病理图 + 提示词
- 输出良恶性、子类、倍率

那么当前 `build_data_GML.py` 的核心假设就会失效：

- “think 段是一个有意义的可比较潜变量”
- “solution 是一段文本，可用 token-level logp 估计”
- “question_content/think_content/solution_content” 这套字段存在

如果你改成结构化分类输出，`build_data_GML.py` 必须重写。

---

## 4.7 阶段 7：训练最终模型

调度位置：

- [run-local-0.6b-gml-pipeline.sh:701](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:701)

启动脚本：

- [train_final_reasoning_model/launch-local-0.6b.sh](/root/VIAL/LLaMA-Factory/variational_reasoning/train/train_final_reasoning_model/launch-local-0.6b.sh:1)

训练配置：

- [final_reasoning_model.yaml](/root/VIAL/LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml:1)

### 4.7.1 输入

- 上一步生成的 `FINAL_MIX_PATH`
- 其数据格式被强制注册为 `prompt/response`

### 4.7.2 输出

- `FINAL_MODEL_PATH=/root/autodl-fs/output/Variational-Reasoning-0.6B-GML-4096`

### 4.7.3 当前任务假设

这一步依然假设：

- 最终还是训练一个纯文本 SFT 模型
- 训练样本是 `prompt -> response`
- 没有图像输入

如果你换成 VLM，这一步也必须换成多模态训练配置。

---

## 5. 当前流程中存在但完整入口默认没用到的阶段

当前仓库里还有一个脚本：

- [sample_from_initial_reasoning_model.py](/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model.py:1)

这个脚本的作用是：

- 固定 posterior 生成的 think 前缀
- 让初始模型继续采样 solution
- 生成 `initial_responses`

对应代码：

- [sample_from_initial_reasoning_model.py:232](/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model.py:232)
- [sample_from_initial_reasoning_model.py:245](/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model.py:245)
- [sample_from_initial_reasoning_model.py:258](/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model.py:258)

但注意：

- 当前 `run-local-0.6b-gml-4096-autodl.sh` 不会调用它
- 当前 `run-local-0.6b-gml-pipeline.sh` 也没有执行这一阶段
- 它更接近 README 中的可选 accuracy-based estimator 分支

因此，对你要改造的完整入口来说，这个脚本不是主干，但它说明整个系统原本就是为“显式思维链文本推理”设计的。

---

## 6. 当前整个系统最强的隐含假设

如果只看 shell 脚本，会误以为这是一个通用训练流水线。实际上不是。

它有 6 个非常强的任务假设：

1. **任务是纯文本生成任务**
2. **数据集里已经有标准 prompt 文本**
3. **存在 question / think / solution 三段式监督结构**
4. **模型是 causal LM，不是 VLM**
5. **GML 的 latent variable 是 token 级 reasoning 文本**
6. **最终目标依然是 prompt-response 文本训练**

这些假设几乎全部与 BreakHis 的多模态分类任务冲突。

---

## 7. 你计划中的 4 个目标，对现有流程意味着什么

你的目标是：

1. 取消第一步 initial reasoning 训练
2. 更换模型为 VLM
3. 更换数据集为 BreakHis，输入是一张图 + 提示词，输出良恶性、种类、倍率
4. 更换提示词为乳腺病理分类/鉴别诊断提示词

### 7.1 目标 1：取消 initial reasoning 训练

如果只是把：

- `RUN_INITIAL_TRAIN=0`

还不够。

因为当前系统后续仍然依赖初始模型：

- 第 4 步初始模型 logp 评分必须用到它
- 第 6 步 GML 数据构建要读取 `think_logps` 和 `answer_logps`
- `after-4samples` 包装器还强制检查初始模型存在

所以“取消 initial reasoning 训练”有 3 条路径：

1. 不训练，但保留一个固定初始模型用于评分
2. 完全删除 initial logp 支路，并重写 `build_data_GML.py`
3. 不再使用这一套 GML 流程，重构成面向 BreakHis 的 VLM pipeline

对你的任务，我更建议第 3 条。

### 7.2 目标 2：换成 VLM

这不是改模型路径这么简单，而是会影响：

- 训练配置
- 推理脚本
- logp 评分脚本
- 数据集格式
- prompt 模板
- 可能还包括 LLaMA-Factory 的模板/processor 配置

### 7.3 目标 3：换成 BreakHis

这意味着当前依赖的这些字段全部会失效：

- `question_content`
- `think_content`
- `solution_content`
- 甚至 `prompt` 本身也不再是唯一输入

你需要新的统一 schema，例如：

- `image_path`
- `prompt`
- `binary_label`
- `subtype_label`
- `magnification_label`
- `core_id`
- `response`

### 7.4 目标 4：改提示词

当前 prompt 模板是一个长篇通用 reasoning system prompt，位置在：

- [estimate_logp_initial_reasoning_model.py:16](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:16)
- [build_data_GML.py:16](/root/VIAL/variational_reasoning/build_data_GML.py:16)
- [sample_from_initial_reasoning_model.py:141](/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model.py:141)

这个模板要求模型输出：

- `Thought`
- `Solution`
- 特殊标记如 `<|begin_of_thought|>`、`<|begin_of_solution|>`

你如果改成病理分类任务，至少要决定：

- 是否继续保留“显式思维链 + 最终答案”结构
- 还是改成直接结构化分类输出

这会直接决定第 4、5、6 步能否保留。

---

## 8. 现有流程里，哪些文件必须修改

下面按“必须修改”和“建议新增/重构”分组。

## 8.1 必须修改的文件

### A. 完整入口与主调度层

1. [variational_reasoning/run-local-0.6b-gml-4096-autodl.sh](/root/VIAL/variational_reasoning/run-local-0.6b-gml-4096-autodl.sh:1)
2. [variational_reasoning/run-local-0.6b-gml-pipeline.sh](/root/VIAL/variational_reasoning/run-local-0.6b-gml-pipeline.sh:1)

必须修改原因：

- 当前默认数据集路径全是 Bespoke-Stratos
- 当前默认模型路径是文本 Qwen3-0.6B
- 当前阶段开关默认会跑完整个文本变分链
- 当前 artifact 命名和状态检查都默认文本推理产物格式

大致怎么改：

- 新增一套 `BREAKHIS_*` 环境变量
- 新增 `TASK_MODE=breakhis_vlm`
- 新增 `RUN_BREAKHIS_METADATA_BUILD`
- 如果放弃原始 GML，删除或旁路 `RUN_INITIAL_LOGP`、`RUN_BUILD_GML`
- 如果保留 GML，至少要让 shell 能切到新的多模态数据构建/打分脚本

### B. posterior 采样脚本

3. [variational_reasoning/sample_from_variational_posterior.py](/root/VIAL/variational_reasoning/sample_from_variational_posterior.py:1)

必须修改原因：

- 当前只支持 `prompt` 文本输入
- 当前使用 `AutoModelForCausalLM`
- 当前输出是自由文本 `posterior_responses`

大致怎么改：

- 支持 `image_path` 或直接 image 列
- 支持 VLM processor / chat template
- 把输出改为结构化分类文本或 JSON
- 如果仍保留 reasoning，至少要把提示词改成病理分类模板

### C. 初始模型打分脚本

4. [variational_reasoning/estimate_logp_initial_reasoning_model.py](/root/VIAL/variational_reasoning/estimate_logp_initial_reasoning_model.py:1)

必须修改原因：

- 当前强依赖 `question_content`、`solution_content`
- 当前评分逻辑是针对 think/solution 两段文本
- 当前是纯文本 causal LM 打分

大致怎么改：

- 如果保留 initial 分支：重写为多模态打分器
- 如果不保留 initial 分支：整个脚本与其 launch wrapper 一起删除出主干

### D. posterior 打分脚本

5. [variational_reasoning/estimate_logp_variational_posterior.py](/root/VIAL/variational_reasoning/estimate_logp_variational_posterior.py:1)

必须修改原因：

- 当前只支持 `prompt + posterior_responses`
- 当前假设是纯文本 token log-prob

大致怎么改：

- 改成支持 VLM 输入
- 或改成只对最终结构化输出字段做打分
- 如果最终不做 token-level variational scoring，可以删除这一层

### E. GML 数据构建

6. [variational_reasoning/build_data_GML.py](/root/VIAL/variational_reasoning/build_data_GML.py:1)

必须修改原因：

- 当前是整个旧系统最重的任务耦合点
- 当前默认存在 `question_content`、`think_content`、`solution_content`
- 当前的最佳候选选择公式是为文本 reasoning 设计的

大致怎么改：

- 如果保留变分思想：重写成适用于分类任务的 candidate ranking 逻辑
- 如果不保留：直接废弃，改成新的 BreakHis 训练集构建脚本

### F. 训练配置

7. [LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml](/root/VIAL/LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml:1)
8. [LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml](/root/VIAL/LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml:1)
9. [LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml](/root/VIAL/LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml:1)

必须修改原因：

- 当前模型是文本 Qwen3-0.6B
- 当前 dataset 名称和 dataset_dir 都不是 BreakHis
- 当前模板是 `template: empty`
- 当前训练目标是纯文本 SFT

大致怎么改：

- 指向支持的 VLM
- 替换数据集注册名
- 设置与多模态训练兼容的模板与字段映射
- 重新计算 `constant_loss_normalizer` 或取消该依赖

---

## 8.2 大概率也要修改的文件

### A. 初始模型采样脚本

10. [variational_reasoning/sample_from_initial_reasoning_model.py](/root/VIAL/variational_reasoning/sample_from_initial_reasoning_model.py:1)

原因：

- 当前虽然不在完整入口主干里，但它同样写死 Bespoke 模板和文本任务假设
- 如果你后续还想保留 accuracy-based estimator，它也得改

### B. `build_data_Acc.py`

11. [variational_reasoning/build_data_Acc.py](/root/VIAL/variational_reasoning/build_data_Acc.py:1)

原因：

- 当前主入口不用它，但它是同系列的另一种数据构建方式
- 如果你未来切到 accuracy-based 路线，也要一起改

### C. 两个 launch wrapper

12. [variational_reasoning/launch-local-0.6b-estimate-initial-logp.sh](/root/VIAL/variational_reasoning/launch-local-0.6b-estimate-initial-logp.sh:1)
13. [variational_reasoning/launch-local-0.6b-estimate-posterior-logp.sh](/root/VIAL/variational_reasoning/launch-local-0.6b-estimate-posterior-logp.sh:1)

原因：

- 如果 logp 阶段被删除或重写，这两个 shell wrapper 也要同步改

---

## 8.3 建议新增的文件

如果你真的要把它改造成 BreakHis + VLM，我建议不要在旧文件里硬塞所有逻辑，而是新增下面这些文件：

1. `variational_reasoning/build_breakhis_metadata.py`
2. `variational_reasoning/build_breakhis_sft_dataset.py`
3. `variational_reasoning/prompts_breakhis.py`
4. `variational_reasoning/eval_breakhis.py`
5. `variational_reasoning/run-breakhis-vlm-pipeline.sh`

这样可以把旧的文本变分流程和新的病理 VLM 流程并存，避免互相污染。

---

## 9. 按你的目标，推荐的改造路线

## 9.1 路线 A：继续保留“变分/GML”思想

如果你执意保留这套 variational 框架，那么建议这样改：

1. 用 BreakHis 构造多模态 posterior 训练集
2. posterior 模型改成 VLM
3. posterior sample 改成图像 + prompt -> reasoning/classification output
4. initial model 也换成 VLM，但可以不训练，只作为固定 scorer
5. 重写 initial logp scorer
6. 重写 posterior logp scorer
7. 重写 `build_data_GML.py`，把 candidate ranking 改成适合分类任务的分数
8. final train 改成多模态最终模型训练

这条路线复杂，但最接近“沿用现有框架”。

## 9.2 路线 B：保留调度框架，放弃旧 GML 数学结构

这是更现实的路线。

做法：

1. 保留 shell 级阶段化调度思想
2. 取消 initial training
3. 取消 initial logp
4. 取消旧 `build_data_GML.py`
5. 新建 BreakHis metadata builder
6. 新建 BreakHis VLM SFT 数据构建器
7. 新建 BreakHis 推理与评估脚本
8. 最终训练直接使用多模态 SFT

这条路线更贴近你的真实任务需求。

## 9.3 路线 C：直接新建 BreakHis pipeline，不再复用 variational_reasoning 核心算法

这是我最推荐的。

原因：

- BreakHis 本质是图像分类/鉴别诊断任务
- 当前旧系统是文本 reasoning 生成系统
- 两者在 latent variable 定义、打分方式、目标函数、数据字段上差异太大

你可以复用的只有：

- shell 调度风格
- AutoDL 环境变量风格
- 输出目录管理
- 状态打印和续跑机制

不要复用的包括：

- `question_content / think_content / solution_content` 这套数据假设
- token-level reasoning GML 分数
- 纯文本 causal LM 评分器

---

## 10. 如果按你的 4 个需求实施，推荐的执行顺序

建议按下面顺序推进，而不是直接改 shell：

### 第一步：先定义 BreakHis 统一数据 schema

建议字段至少有：

- `image_path`
- `prompt`
- `binary_label`
- `subtype_label`
- `magnification_label`
- `core_id`
- `split`
- `response`

如果你保留 reasoning，还可以加：

- `reasoning_target`

### 第二步：先定义最终输出格式

建议统一成强约束结构化输出，例如：

```text
<diagnosis>
binary: malignant
subtype: ductal_carcinoma
magnification: 200X
</diagnosis>
```

或者 JSON。

这样后续评估最稳定。

### 第三步：再写病理提示词模板

提示词应明确要求：

- 判断良恶性
- 给出子类
- 判断倍率
- 给出鉴别诊断线索
- 按固定格式输出

### 第四步：再决定是否保留 initial / posterior / GML 三段结构

这是最大的架构选择。

如果你不先定这件事，后面的脚本会反复返工。

### 第五步：最后再改 shell pipeline

因为 shell 只是调度层，不是任务定义层。

---

## 11. 最终建议

如果你的真实目标是：

- 使用 BreakHis
- 输入图像 + 提示词
- 输出良恶性、子类、倍率
- 用提示词指导模型进行病理分类和鉴别诊断

那么最合理的方式不是“把当前文本变分流程微调成图像分类流程”，而是：

- 保留它的调度形式
- 重建它的数据、推理和训练核心

也就是说，你真正应该复用的是：

- 目录结构管理
- AutoDL 调度方式
- 状态检测与续跑逻辑

而不应该强行复用的是：

- Bespoke-Stratos 数据格式
- 初始模型/后验模型的文本 reasoning 打分逻辑
- GML 里针对 think/solution 的 token-level 公式

---

## 12. 面向后续开发的文件修改清单

### 12.1 必改

- `variational_reasoning/run-local-0.6b-gml-4096-autodl.sh`
- `variational_reasoning/run-local-0.6b-gml-pipeline.sh`
- `variational_reasoning/sample_from_variational_posterior.py`
- `variational_reasoning/estimate_logp_initial_reasoning_model.py`
- `variational_reasoning/estimate_logp_variational_posterior.py`
- `variational_reasoning/build_data_GML.py`
- `LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml`
- `LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml`
- `LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml`

### 12.2 建议一起改

- `variational_reasoning/sample_from_initial_reasoning_model.py`
- `variational_reasoning/build_data_Acc.py`
- `variational_reasoning/launch-local-0.6b-estimate-initial-logp.sh`
- `variational_reasoning/launch-local-0.6b-estimate-posterior-logp.sh`

### 12.3 建议新增

- `variational_reasoning/build_breakhis_metadata.py`
- `variational_reasoning/build_breakhis_sft_dataset.py`
- `variational_reasoning/prompts_breakhis.py`
- `variational_reasoning/eval_breakhis.py`
- `variational_reasoning/run-breakhis-vlm-pipeline.sh`

---

## 13. 最后给出一个最务实的改造判断

如果后续你要的是“尽快能跑、尽快能训、尽快能评估”的 BreakHis VLM 版本，那么最务实的路线是：

1. 不保留 `initial reasoning` 训练
2. 不保留旧 `initial logp` 打分
3. 不保留旧 `build_data_GML.py` 评分逻辑
4. 直接新建 BreakHis VLM 数据构建 + 训练 + 评估 pipeline
5. 只复用现有 shell 调度和 AutoDL 风格

如果你后续要，我可以在下一步继续直接做两件事之一：

1. 继续输出一份“BreakHis + VLM 版新 pipeline 设计文档”
2. 直接开始落代码，先生成 BreakHis metadata 和新的 prompt/data schema
