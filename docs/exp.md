# VIAL 多模态病理图像改造完整计划

## 1. 目标概述

本次改造的目标是将当前基于纯文本 `prompt/response` 的 variational-reasoning 流程，升级为面向乳腺癌病理组织图像的多模态 VLM 流程，并与 Qwen 原始对话模板对齐。

已确定的关键决策如下：

- 主模型使用本地 `models/Qwen3-VL-2B-Thinking`
- 多模态生成后端必须使用 `vLLM`
- v1 输入粒度采用 BreaKHis 单张病理图
- 去掉 `initial` 第一步蒸馏训练
- 保留 posterior 训练、posterior 采样、logp 估计、GML 数据构建和 final 训练
- 对话模板切到 Qwen 原生 chat template，不再使用手写 `<|im_start|>` 模板
- 医学提示词按病理分类任务重构
- 最终答案格式统一为：
  `benign_or_malignant,subtype`
- 答案示例：
  `malignant,ductal_carcinoma`

---

## 2. 改造范围

本次改造覆盖以下部分：

1. 多模态数据输入
2. Qwen 原生对话模板对齐
3. 医学提示词重构
4. posterior 训练数据结构改造
5. posterior 的 `vLLM` 多模态采样改造
6. initial / posterior logp 估计脚本改造
7. GML 数据构建脚本改造
8. final 训练数据与配置改造
9. 自动打分答案格式与解析规则统一
10. pipeline 脚本任务模式改造

不在本轮范围内的内容：

- 多倍率多图联合输入
- 检测框监督训练
- 分割任务
- 临床报告生成
- 完整临床级安全输出系统

---

## 3. 当前仓库现状总结

### 3.1 当前主流程仍是纯文本流程

当前 variational reasoning 的关键脚本默认假设输入是纯文本：

- `variational_reasoning/sample_from_variational_posterior.py`
- `variational_reasoning/estimate_logp_initial_reasoning_model.py`
- `variational_reasoning/estimate_logp_variational_posterior.py`
- `variational_reasoning/build_data_GML.py`

这些脚本当前依赖：

- `prompt`
- `response`
- `question_content`
- `think_content`
- `solution_content`

并且内部大量使用手写模板函数，例如：

- `apply_bespoke_stratos_reasoning_prompt_template`
- `apply_bespoke_stratos_reasoning_response_template`

### 3.2 当前训练配置仍使用空模板

以下配置仍是：

```yaml
template: empty
```

涉及：

- `LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml`
- `LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml`
- `LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml`

### 3.3 LLaMA-Factory 已经具备多模态能力

仓库中已经有现成能力可复用：

- `qwen2_vl` 模板
- 多模态 `messages + images` 数据格式
- `mm_plugin`
- `processor`
- `vLLM` 多模态推理接入
- `limit_mm_per_prompt`
- `multi_modal_data={"image": ...}`

因此这次改造的核心不是从零搭建多模态，而是把 variational-reasoning 这条文本链路迁移到现有的多模态能力之上。

---

## 4. 目标数据格式设计

## 4.1 v1 数据粒度

v1 每条样本对应一张 BreaKHis 病理图像。

不做多倍率拼接，不做同病灶多图联合。

## 4.2 样本字段设计

每条基础样本建议至少包含：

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

推荐字段示例：

```json
{
  "sample_id": "SOB_B_A-14-22549AB-100-001",
  "prompt_idx": 0,
  "image_path": "BreakHis_data/.../SOB_B_A-14-22549AB-100-001.png",
  "images": ["BreakHis_data/.../SOB_B_A-14-22549AB-100-001.png"],
  "messages": [
    {
      "role": "system",
      "content": "..."
    },
    {
      "role": "user",
      "content": "<image>..."
    },
    {
      "role": "assistant",
      "content": "..."
    }
  ],
  "binary_label": "benign",
  "subtype_label": "adenosis",
  "magnification": "100X",
  "patient_or_core_id": "14-22549AB"
}
```

## 4.3 标签标准

### 二分类字段

只允许：

- `benign`
- `malignant`

### 八分类字段

只允许：

- `adenosis`
- `fibroadenoma`
- `phyllodes_tumor`
- `tubular_adenoma`
- `ductal_carcinoma`
- `lobular_carcinoma`
- `mucinous_carcinoma`
- `papillary_carcinoma`

---

## 5. 对话模板改造

## 5.1 总体原则

不再手写旧版模板：

- 不再直接拼 `<|im_start|>system`
- 不再手写 `<|begin_of_thought|>`
- 不再手写 `<|begin_of_solution|>`

统一改成：

- 使用 Qwen 原生 chat template
- 使用 tokenizer / processor 的 `apply_chat_template`
- 使用图像占位符和 `messages + images`

## 5.2 模板实现方向

训练和采样主路径统一依赖：

- `LLaMA-Factory` 的 `qwen2_vl` 模板链路
- 或与 `Qwen3-VL-2B-Thinking` 兼容的 Qwen-VL chat template

即：

- 训练侧模板
- posterior 采样模板
- logp 估计模板

必须来自同一套消息构造逻辑，不能一部分用手写字符串，一部分用原生模板。

## 5.3 要删除的旧逻辑

需要从主路径移除：

- `apply_bespoke_stratos_reasoning_prompt_template`
- `apply_bespoke_stratos_reasoning_response_template`
- 各脚本中硬编码的 `<|im_start|>...<|im_end|>` 拼接

---

## 6. 医学提示词改造

## 6.1 设计目标

提示词应从“通用长思维 reasoning prompt”改为“病理图像分类任务 prompt”。

重点目标：

- 贴合乳腺癌病理图像分类
- 兼容 BreaKHis 八分类
- 保持推理过程有结构
- 方便最终答案标准化打分

## 6.2 提示词分层

建议保留两套 system prompt：

### A. Variational Posterior Prompt

用途：

- posterior 训练
- posterior 采样

特点：

- 允许使用 hint
- 强调根据 hint 构造更有助于正确分类的推理过程
- 强调图像观察与病理证据链

### B. Final / Policy Prompt

用途：

- final reasoning model 训练
- final 推理

特点：

- 不暴露类别 hint
- 强调医学观察顺序
- 强调谨慎结论
- 强调最终答案必须标准化输出

## 6.3 医学提示词内容重点

医学知识主参考：

- `docs/medical_pro.md`
- `docs/breakhis_dataset_analysis.md`

提示词中要覆盖的核心观察维度：

- 组织结构整体形态
- 推挤性或浸润性边界
- 间质反应
- 腺体/导管排列
- 双层结构完整性
- 细胞异型性
- 核质比
- 核仁与染色质状态
- 分裂象
- 不同病理亚型的区分点

## 6.4 Grounding 风格要求

可以加入文本级 grounding 提示，例如：

- 指出怀疑区域
- 指出关键组织结构位置
- 指出支持判断的 ROI 描述

但 v1 只做文本层约束，不引入检测框监督或结构化框输出。

---

## 7. 标准答案格式设计

## 7.1 最终答案格式

最终答案必须固定为：

```text
<benign_or_malignant>,<subtype>
```

示例：

```text
benign,fibroadenoma
malignant,ductal_carcinoma
```

## 7.2 输出约束

提示词中必须明确要求：

- 最终答案放在最后一行
- 最后一行只输出答案字符串
- 不加解释
- 不加额外标点
- 不加中文
- 不加多余空格

## 7.3 合法输出集合

合法第一字段：

- `benign`
- `malignant`

合法第二字段：

- `adenosis`
- `fibroadenoma`
- `phyllodes_tumor`
- `tubular_adenoma`
- `ductal_carcinoma`
- `lobular_carcinoma`
- `mucinous_carcinoma`
- `papillary_carcinoma`

## 7.4 打分解析策略

自动打分器只认最后一行。

解析规则：

1. 读取最后一个非空行
2. 按逗号切分
3. 必须恰好得到 2 个字段
4. 两个字段必须属于合法标签集合
5. 非法则视为解析失败

建议同时输出两个打分结果：

- binary 命中
- subtype 命中

以及一个联合命中：

- `binary == correct && subtype == correct`

---

## 8. 变分推理链路重构

## 8.1 删除的阶段

删除：

- `initial` 第一步蒸馏训练

即不再训练单独的初始 reasoning model。

## 8.2 保留的阶段

保留：

1. variational posterior 训练
2. posterior 采样
3. initial model logp 估计
4. posterior model logp 估计
5. GML 数据构建
6. final reasoning model 训练

## 8.3 `π_θ0` 的处理方式

去掉蒸馏训练后，`π_θ0` 默认使用冻结的 base VLM：

- `models/Qwen3-VL-2B-Thinking`

用途：

- initial logp 估计
- 与 posterior logp 共同参与 GML 权重计算

---

## 9. vLLM 多模态采样方案

## 9.1 主原则

多模态生成后端必须使用 `vLLM`。

不再把 Transformers 作为默认采样主路径。

若环境不支持，应显式报错，而不是自动回退。

## 9.2 当前纯文本采样的问题

当前 `sample_from_variational_posterior.py` 使用：

```python
llm.generate(prompts, sampling_params=...)
```

这只适合纯文本字符串输入，不适合多模态图像。

## 9.3 改造后的输入形态

posterior 采样应改为构造：

```python
vllm_inputs = [
  {
    "prompt_token_ids": ...,
    "multi_modal_data": {
      "image": [...]
    }
  }
]
```

而不是字符串 `prompts` 列表。

## 9.4 输入构造路径

统一流程：

1. 从样本读取 `messages` 和 `images`
2. 用 tokenizer / processor 的原生模板生成 prompt
3. 得到 `prompt_token_ids`
4. 用多模态插件或等价逻辑处理图像
5. 构造 `multi_modal_data={"image": ...}`
6. 喂给 `vLLM.generate(...)`

## 9.5 推荐复用的现有实现

直接参考：

- `LLaMA-Factory/scripts/vllm_infer.py`
- `LLaMA-Factory/src/llamafactory/chat/vllm_engine.py`

这些代码已经展示了：

- `limit_mm_per_prompt`
- `multi_modal_data`
- 图像 regularization
- `prompt_token_ids` 推理方式

## 9.6 `limit_mm_per_prompt`

v1 单图任务建议固定：

```python
{"image": 1}
```

如果后续扩展多倍率多图，再提升这个限制。

## 9.7 采样脚本改造要求

`sample_from_variational_posterior.py` 改造后应支持：

- `--dataset_path`
- `--model_name_or_path`
- `--tensor_parallel_size`
- `--gpu_memory_utilization`
- `--max_tokens`
- `--limit_mm_per_prompt`
- `--image_max_pixels`
- `--image_min_pixels`

并且保存结果时保留：

- `posterior_responses`
- `prompt_idx`
- `image_path`
- `binary_label`
- `subtype_label`

---

## 10. logp 估计脚本改造

## 10.1 当前问题

当前脚本假设输入是：

- 文本 `prompt`
- 文本 `posterior_responses`

并通过手写模板重建输入。

这与多模态图像任务不兼容。

## 10.2 改造目标

以下脚本都要迁移到多模态输入：

- `estimate_logp_initial_reasoning_model.py`
- `estimate_logp_variational_posterior.py`

## 10.3 新输入组成

logp 计算时每条输入应由以下部分共同构成：

- 图像
- system prompt
- user message
- posterior thought / response
- 最终标准答案字符串

## 10.4 模板一致性要求

posterior sampling、logp 估计、final 训练三者必须共享同一种消息构造逻辑。

不能出现：

- sampling 用原生 template
- scoring 用手写 prompt
- final training 又用另一种模板

## 10.5 final answer 拼接规则

logp 估计阶段需要评估的最终答案文本应使用标准格式：

```text
benign_or_malignant,subtype
```

例如：

```text
malignant,ductal_carcinoma
```

而不是旧的 `solution_content` 自由文本。

---

## 11. GML 数据构建改造

## 11.1 当前问题

当前 `build_data_GML.py` 会输出纯文本：

- `prompt`
- `response`

这会让 final 训练重新退化成纯文本任务。

## 11.2 改造目标

GML 构建后输出的 final 数据集必须仍然保留：

- `messages`
- `images`
- `image_path`
- `binary_label`
- `subtype_label`
- `source`

即 final 训练集仍是多模态样本，而不是纯文本 prompt-response 样本。

## 11.3 response 结构

最终保留的 assistant 输出可以由两部分组成：

1. 推理内容
2. 最后一行标准答案

例如：

```text
[结构化医学推理过程...]

malignant,ductal_carcinoma
```

## 11.4 source 字段

`source` 字段继续保留，用于标识样本来源：

- 选中的 posterior 样本
- 回退样本
- 原始样本

---

## 12. 训练配置改造

## 12.1 模型路径改造

所有相关训练配置应切到：

```yaml
model_name_or_path: /root/VIAL/models/Qwen3-VL-2B-Thinking
```

实际路径以仓库内存在的本地路径为准。

## 12.2 模板改造

将：

```yaml
template: empty
```

改为与 Qwen3-VL 兼容的视觉模板。

若本仓库对 `Qwen3-VL-2B-Thinking` 直接复用 `qwen2_vl` 可行，则先用该模板。

## 12.3 增加多模态相关配置

如：

```yaml
image_max_pixels: ...
image_min_pixels: ...
```

并确保：

- `remove_unused_columns = False`
- 多模态列不会被训练器丢弃

## 12.4 posterior 训练配置

改造：

- `variational_posterior.yaml`

使其能够读取多模态 posterior 训练数据集。

## 12.5 final 训练配置

改造：

- `final_reasoning_model.yaml`

使其读取 GML 构建后的多模态 final 数据集。

---

## 13. pipeline 脚本改造

## 13.1 增加任务模式

建议在 pipeline 中增加：

```bash
TASK_MODE=breakhis_vlm
```

用于控制：

- 数据源
- 模型路径
- chat template
- vLLM backend
- 输出目录
- 评分逻辑

## 13.2 pipeline 行为变化

新的 pipeline 应反映以下阶段顺序：

1. 训练 posterior
2. 用 `vLLM` 对 posterior 执行多模态采样
3. 用冻结 base VLM 估计 initial logp
4. 用 posterior 模型估计 posterior logp
5. 构建多模态 GML 数据集
6. 训练 final reasoning model

## 13.3 明确移除旧阶段

不再运行：

- `train_initial_reasoning_model`

---

## 14. 自动打分与验证器设计

## 14.1 打分目标

后续打分应尽量不依赖自然语言推理文本，而只依赖标准答案行。

## 14.2 打分内容

建议同时计算：

- `binary_accuracy`
- `subtype_accuracy`
- `joint_accuracy`

## 14.3 解析逻辑

模型输出解析流程：

1. 抽取最后一个非空行
2. 判断是否符合 `a,b` 格式
3. 检查 `a` 是否属于 `{benign, malignant}`
4. 检查 `b` 是否属于八分类集合
5. 若合法则进入打分
6. 若不合法则记为解析失败

## 14.4 容错策略

v1 推荐采用严格解析，不做过多宽松映射。

即：

- 不接受中文标签
- 不接受空格变体
- 不接受额外说明
- 不接受自然语言句子

这样可以保证训练目标和打分目标一致。

---

## 15. 测试计划

## 15.1 数据层测试

- 验证 BreaKHis 图像能正确加载
- 验证标签解析正确
- 验证 `messages + images` 能被 LLaMA-Factory 正常读取
- 验证 dataset 中 `image_path`、`binary_label`、`subtype_label` 保持一致

## 15.2 模板层测试

- 验证训练侧使用 Qwen 原生 template
- 验证 posterior / final 两套 prompt 的 hint 策略不同
- 验证最后一行答案格式严格为 `binary,subtype`

## 15.3 vLLM 采样测试

- 单样本采样 smoke test
- 小批量 8 条样本采样测试
- 验证 `prompt_token_ids + multi_modal_data` 输入成功
- 验证 `limit_mm_per_prompt={"image":1}` 生效

## 15.4 logp 测试

- initial logp 单样本测试
- posterior logp 单样本测试
- 检查 `prompt_idx` 对齐
- 检查图像输入未丢失

## 15.5 GML 测试

- 验证 GML 输出样本仍保留图像列
- 验证 source 字段正确
- 验证 final 数据集能直接进入训练

## 15.6 训练测试

- posterior 训练最小样本 smoke test
- final 训练最小样本 smoke test

## 15.7 端到端测试

至少做一次小规模链路测试：

1. 样本解析
2. posterior 训练
3. posterior `vLLM` 采样
4. initial / posterior logp
5. GML 构建
6. final 训练

---

## 16. 主要实施清单

## 16.1 数据与标签层

需要改造或新增：

- BreaKHis 多模态数据集构建脚本
- `dataset_info.json` 注册逻辑
- 标签标准化逻辑
- 最终答案标准化逻辑

## 16.2 模板与提示词层

需要改造：

- 旧 bespoke prompt builder 删除
- posterior prompt 重写
- final prompt 重写
- Qwen 原生 template 对接

## 16.3 posterior 采样层

需要改造：

- `variational_reasoning/sample_from_variational_posterior.py`

重点：

- 改成 `vLLM` 多模态输入
- 不再用字符串 prompt 列表

## 16.4 logp 层

需要改造：

- `variational_reasoning/estimate_logp_initial_reasoning_model.py`
- `variational_reasoning/estimate_logp_variational_posterior.py`

重点：

- 支持图像输入
- 支持标准答案格式
- 与 chat template 对齐

## 16.5 GML 层

需要改造：

- `variational_reasoning/build_data_GML.py`

重点：

- 输出多模态 final 数据集
- 保留图像列
- 不退化为纯文本 prompt-response

## 16.6 训练配置层

需要改造：

- `LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml`
- `LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml`

需要确认是否保留但废弃：

- `LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml`

## 16.7 pipeline 层

需要改造：

- `variational_reasoning/run-local-0.6b-gml-pipeline.sh`
- `variational_reasoning/run-local-0.6b-gml-4096-autodl.sh`
- 其他关联 launch 脚本

---

## 17. 默认实施假设

以下假设已作为默认方案写入计划：

- 使用 `models/Qwen3-VL-2B-Thinking`
- 单图输入，不做多图拼接
- `vLLM` 作为唯一主采样后端
- 不再训练 initial 蒸馏模型
- 使用冻结 base VLM 参与 initial logp scoring
- 提示词面向病理研究分类，不扩展为检测/分割/报告生成
- 最终答案格式固定为 `binary,subtype`
- 打分严格基于最后一行精确解析

---

## 18. 建议的下一步细化顺序

建议按以下顺序继续展开实施细节：

1. 多模态数据集字段设计与 `dataset_info.json` 注册方式
2. `vLLM` 多模态 posterior 采样脚本重写方案
3. 医学 prompt 与标准答案输出模板
4. logp 脚本如何接入图像与标准答案
5. GML 数据集输出结构
6. pipeline 命令与配置改造

---

## 19. 交付标准

当以下条件全部满足时，可认为本轮改造计划落地完成：

- BreaKHis 单图样本可被多模态数据流正确读取
- posterior 能基于图像经 `vLLM` 成功采样
- initial / posterior logp 能处理多模态输入
- GML 数据构建结果仍保留图像列
- final 模型可在多模态数据集上训练
- 最终输出答案稳定为 `binary,subtype`
- 自动打分能稳定解析并计算二分类、亚型分类、联合准确率

---
