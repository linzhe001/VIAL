# BreakHis/VLM Full Train 与原始 LLM GML Full Train 对比

本文档只比较两个 full train 流程：

1. 原始 LLM 版 `0.6B + GML + 4096` full train。
2. 当前 BreakHis + Qwen3-VL 版 full train。

重点说明：

- 两个 full train 的阶段差异。
- 数据集在训练/采样前如何处理。
- `initial_think_logps`、`posterior_logps`、`answer_logps` 在当前 VLM 版里的语义。
- final GML mix 如何构造，final 模型到底怎么训练。
- 本次对 `constant_loss_normalizer` 的增量修复，以及仍然存在的隐患。

所有流程图都使用普通 Markdown 代码块里的线框图，不依赖 Mermaid 插件。

## 一句话结论

原始 LLM full train 是一套纯文本 GML 流程：

```text
processed text datasets
  -> train initial model
  -> train posterior model
  -> sample posterior responses
  -> initial/posterior logp scoring
  -> build GML text mix
  -> train final text reasoning model
```

当前 BreakHis/VLM full train 是多模态改造后的流程：

```text
prebuilt BreakHis VLM dataset
  -> train posterior VLM
  -> sample posterior thoughts from images
  -> score thoughts with base VLM and posterior VLM
  -> build final VLM GML mix
  -> train final VLM from base Qwen3-VL
```

当前 VLM full train 和原始 LLM full train 不再完全等价。最主要的变化是：

- 输入从纯文本变成 `image + prompt`。
- posterior sampling 使用带 true label hint 的 posterior prompt。
- initial thought scoring 已改成 `final prompt + no true label hint`。
- final GML mix 使用 `final prompt + image` 作为输入，用 `selected thought + true subtype label` 作为 assistant target。
- `constant_loss_normalizer` 已改成同时支持旧 LLM 的 `prompt/response` 和 VLM 的 `messages/images` 格式。

## 原始 LLM Full Train

原始入口主要是：

- `variational_reasoning/run-local-0.6b-gml-4096-autodl.sh`
- `variational_reasoning/run-local-0.6b-gml-pipeline.sh`

它本身不从 raw 数据现场构建训练数据，而是假设几份处理好的文本数据集已经存在。

## 原始 LLM 数据准备

原始 full train 依赖三类已经处理好的文本数据：

```text
+-------------------------------+
| raw / source reasoning data   |
+---------------+---------------+
                |
                | offline preprocessing
                | not done inside full train script
                v
+-------------------------------+
| Bespoke-Stratos-17k-Reasoning-4096 |
| for initial reasoning model training |
+-------------------------------+

+----------------------------------------+
| Bespoke-Stratos-17k-Train-Posterior-PB-4096 |
| for variational posterior training          |
+----------------------------------------+

+--------------------------------------+
| Bespoke-Stratos-17k-Reformatted-4096 |
| for logp / GML stages                |
| fields: question / think / solution  |
+--------------------------------------+
```

原始 full train 脚本主要传入这些路径：

```text
INITIAL_TRAIN_DATASET_NAME=Bespoke-Stratos-17k-Reasoning-4096
POSTERIOR_TRAIN_DATASET_NAME=Bespoke-Stratos-17k-Train-Posterior-PB-4096
BESPOKE_REFORMATTED_PATH=Bespoke-Stratos-17k-Reformatted-4096
```

原始数据集核心字段是纯文本字段，例如：

```text
prompt
response
question_content
think_content
solution_content
```

## 原始 LLM Full Train 阶段

```text
+--------------------------------------+
| processed initial reasoning dataset  |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 1. train initial reasoning model     |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| Initial reasoning model              |
+--------------------------------------+

+--------------------------------------+
| processed posterior training dataset |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 2. train variational posterior model |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| Posterior model                      |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 3. sample posterior responses        |
| seeds / splits 0 1 2 3               |
+------------------+-------------------+
                   |
                   +-----------------------------+
                   |                             |
                   v                             v
+--------------------------------------+  +--------------------------------------+
| 4. initial-model logp scoring        |  | 5. posterior-model logp scoring      |
| outputs: think_logps, answer_logps   |  | outputs: response_logps              |
+------------------+-------------------+  +------------------+-------------------+
                   |                                         |
                   +---------------------+-------------------+
                                         v
                         +--------------------------------+
                         | 6. build GML mix              |
                         | choose best posterior response|
                         +----------------+---------------+
                                          |
                                          v
                         +--------------------------------+
                         | 7. train final reasoning LM   |
                         +--------------------------------+
```

## 原始 LLM GML 分数

原始 GML 构建对每个样本、每个 seed/split 的 candidate 计算：

```text
score = initial_answer_logps.mean()
      + (initial_think_logps - posterior_logps).mean()
```

流程是：

```text
+--------------------------+       +-------------------+
| initial_answer_logps     |------>| mean              |
+--------------------------+       +---------+---------+
                                             |
                                             v
+--------------------------+       +-------------------+       +---------------------+
| initial_think_logps      |------>| aligned diff      |------>| GML candidate score |
+--------------------------+       | think - posterior |       +----------+----------+
                                   +---------+---------+                  |
+--------------------------+                 ^                            |
| posterior response_logps |-----------------+                            v
+--------------------------+                              +--------------------------+
                                                          | choose best seed/split   |
                                                          +------------+-------------+
                                                                       |
                                                                       v
                                                          +--------------------------+
                                                          | chosen thought + answer  |
                                                          +--------------------------+
```

原始版本的强假设是：latent variable 是 token 级 reasoning text，最终仍然训练文本 reasoning model。

## 当前 BreakHis/VLM Full Train

当前 readable full train 脚本是：

- `variational_reasoning/run-breakhis-full-train-autodl-flat.sh`

它使用：

```text
BASE_MODEL_PATH=/root/VIAL/models/Qwen3-VL-2B-Thinking
TRAIN_DATASET_PATH=/autodl-fs/data/datasets/breakhis_variational_posterior
FINAL_MIX_PATH=/autodl-fs/data/datasets/breakhis_variational_gml_mix
POSTERIOR_MODEL_PATH=/autodl-fs/data/output/Variational-Posterior-Qwen3-VL-2B
FINAL_MODEL_PATH=/autodl-fs/data/output/Variational-Reasoning-Qwen3-VL-2B-GML
```

## 当前 VLM 数据准备

当前 full train 使用的 full BreakHis posterior dataset 路径是：

```text
/autodl-fs/data/datasets/breakhis_variational_posterior
```

该数据集可以由下面的脚本从 raw BreakHis 图像目录构建：

```text
python3 variational_reasoning/create_breakhis_full_dataset.py \
  --raw_root /autodl-fs/data/BreakHis_data \
  --output_dir /autodl-fs/data/datasets/breakhis_variational_posterior
```

full train 脚本本身仍然只检查这个数据集是否存在，不会自动重建它。因此第一次 full train 前需要先运行上面的构建脚本。

这也是 smoke 脚本和 full 脚本编号看起来不一致的原因：

```text
run-breakhis-single-sample-smoke-autodl-flat.sh:
  #2 create 1-sample smoke dataset
  #3 train posterior
  #4 sample posterior
  #5 score initial logp
  #6 score posterior logp
  #7 build GML mix
  #8 train final model

run-breakhis-full-train-autodl-flat.sh:
  #2 train posterior
  #3 sample posterior
  #4 score initial + posterior logp
  #5 build GML mix
  #6 train final model
```

full 脚本不是少了 posterior / sampling / scoring / GML / final training 阶段。
它少的是现场创建数据集这一步，因为 full dataset 被视为预先构建好的输入；另外 full 脚本把 initial logp 和 posterior logp 放在同一个注释 section 下，但实际运行日志仍然分别打印：

```text
stage "3/6 score posterior thoughts with initial model"
stage "4/6 score posterior thoughts with posterior model"
```

当前构建出的数据格式是：

```text
messages
images
image_path
binary_label
subtype_label
magnification
source_split
patient_or_core_id
```

其中 `messages` 是 posterior training 用的 ShareGPT conversation：

```text
system: posterior system prompt
user: image instruction + magnification + true label hint
assistant: true subtype label
```

注意：BreakHis 原始数据没有人工 free-text pathology rationale，所以当前 posterior training target 默认只使用真实 subtype label，避免伪造视觉证据。

其中 LLaMA-Factory 训练主要依赖：

```text
messages -> ShareGPT conversation
images   -> image path list
```

典型注册格式是：

```json
{
  "breakhis_variational_posterior": {
    "file_name": "breakhis_variational_posterior/data",
    "split": "train",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages",
      "images": "images"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  }
}
```

## Qwen3-VL Processor / Tokenizer 适配说明

当前 BreakHis/VLM 流程要求 Transformers 能正确加载 Qwen3-VL 的 multimodal processor。
本地兼容性结论是：

```text
AutoProcessor.from_pretrained(Qwen3-VL-2B-Thinking)
  -> Qwen3VLProcessor
     image_processor: Qwen2VLImageProcessorFast
     video_processor: Qwen3VLVideoProcessor
     tokenizer: Qwen2TokenizerFast
```

这里 `Qwen2TokenizerFast` 不是误用 Qwen2-VL 模型，也不是降级成 Qwen2 checkpoint。
它是 Transformers 官方 Qwen3-VL processor 复用的文本 tokenizer 实现类。
当前官方 Transformers 中没有单独的 `Qwen3VLTokenizerFast` / `Qwen3TokenizerFast` 类。

本地模型文件也明确指向这个组合：

```text
/root/VIAL/models/Qwen3-VL-2B-Thinking/preprocessor_config.json:
  processor_class = Qwen3VLProcessor
  image_processor_type = Qwen2VLImageProcessorFast

/root/VIAL/models/Qwen3-VL-2B-Thinking/video_preprocessor_config.json:
  processor_class = Qwen3VLProcessor
  video_processor_type = Qwen3VLVideoProcessor

/root/VIAL/models/Qwen3-VL-2B-Thinking/tokenizer_config.json:
  tokenizer_class = Qwen2Tokenizer

/root/VIAL/models/Qwen3-VL-2B-Thinking/config.json:
  model_type = qwen3_vl
```

因此适配 LLaMA-Factory 时，正确目标是让数据链路保留并使用 `Qwen3VLProcessor`，
而不是强行寻找或替换成不存在的 Qwen3 专用 tokenizer 类。

已在本地环境验证：

```text
transformers 4.57.6
AutoProcessor instance: Qwen3VLProcessor
processor.tokenizer instance: Qwen2TokenizerFast
AutoTokenizer instance: Qwen2TokenizerFast
Qwen3VLProcessor.tokenizer_class: ("Qwen2Tokenizer", "Qwen2TokenizerFast")
```

官方依据：

- Hugging Face Transformers Qwen3-VL 文档中，`Qwen3VLProcessor` 的 tokenizer 参数是 `Qwen2TokenizerFast`。
- Hugging Face Transformers 源码中，`Qwen3VLProcessor.tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")`。
- Qwen3-VL 官方 README 推理示例使用 `AutoProcessor.from_pretrained(...)`，不使用单独的 Qwen3 tokenizer 类。

## 当前 VLM Full Train 阶段

```text
+--------------------------------------+
| prebuilt BreakHis posterior dataset  |
| messages + images + labels metadata  |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 1. train variational posterior VLM   |
| base = Qwen3-VL-2B-Thinking          |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| Posterior Qwen3-VL model             |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 2. sample posterior thoughts         |
| image + posterior prompt + label hint|
| seeds 0 1 2 3                        |
+------------------+-------------------+
                   |
                   +-----------------------------+
                   |                             |
                   v                             v
+--------------------------------------+  +--------------------------------------+
| 3. initial thought / answer scoring  |  | 4. posterior thought scoring         |
| base Qwen3-VL scorer                 |  | posterior Qwen3-VL scorer            |
+------------------+-------------------+  +------------------+-------------------+
                   |                                         |
                   +---------------------+-------------------+
                                         v
                         +--------------------------------+
                         | 5. build full GML mix          |
                         | selected thought + true label  |
                         +----------------+---------------+
                                          |
                                          v
                         +--------------------------------+
                         | 6. train final GML reasoning VLM |
                         | base = Qwen3-VL-2B-Thinking      |
                         +--------------------------------+
```

当前 VLM full train 不训练 initial model。initial scorer 使用 fixed base Qwen3-VL。

## 当前 Prompt 语义

配置文件是：

- `variational_reasoning/breakhis_task_config.yaml`

核心 prompt style：

| prompt style | 是否带 true label hint | 用途 |
|---|---:|---|
| `posterior` | 是 | posterior training、posterior sampling、posterior logp scoring |
| `final` | 否 | initial thought logp scoring、final GML mix、final model training |

## 当前 initial_think_logps 的增量改进

之前 VLM 版本里，initial thought scoring 使用：

```text
prompt_style = posterior
use_hint = true
```

这意味着 `initial_think_logps` 也会看到 true label hint。这样虽然能跑通，但语义上比较弱：

```text
initial_think_logps:
  base model under posterior prompt + true label hint

posterior_logps:
  posterior model under posterior prompt + true label hint
```

二者差别主要来自模型权重，而不是“initial 不看答案、posterior 看答案”。

现在 BreakHis full flat 脚本中的 initial thought scoring 已改成：

```text
--think_prompt_style final
--think_use_hint false
```

对于 full train，当前语义是：

```text
+-----------------------------+       +-----------------------------+
| image + final prompt        |------>| Initial/base model scorer   |
| no true label hint          |       | target = posterior thought  |
+-----------------------------+       +-------------+---------------+
                                                    |
                                                    v
                                          +-------------------+
                                          | think_logps       |
                                          +-------------------+

+-----------------------------+       +-----------------------------+
| image + posterior prompt    |------>| Posterior model scorer      |
| true label hint             |       | target = posterior thought  |
+-----------------------------+       +-------------+---------------+
                                                    |
                                                    v
                                          +-------------------+
                                          | response_logps    |
                                          +-------------------+
```

这个改动让 `initial_think_logps` 更接近：

```text
base VLM 在正常诊断 prompt 下，对 posterior thought 的支持度
```

但它也带来一个需要承认的 tradeoff：

```text
initial_think_logps 和 posterior_logps 不再是同一个 prompt context 下的 logp 差。
```

因此当前 VLM GML score 的解释应当是：

```text
answer likelihood under normal final prompt
+ normal-prompt support for selected thought
- posterior-prompt support for selected thought
```

而不是原始 LLM 中严格同上下文的 thought logp correction。

## 当前 final GML Mix 如何构建

`build_data_GML.py` 对每个样本的多个 posterior thought 候选打分，并选择一个 best thought。

```text
+------------------------------+
| same image / same sample      |
+--------------+---------------+
               |
               v
+------------------------------------------------------------+
| posterior thought candidates                               |
| - seed 0 thought                                           |
| - seed 1 thought                                           |
| - seed 2 thought                                           |
| - seed 3 thought                                           |
+------------------------------+-----------------------------+
                               |
                               v
+------------------------------------------------------------+
| candidate score                                             |
| score = mean(answer_logps)                                  |
|       + mean(initial_think_logps - posterior_logps)         |
+------------------------------+-----------------------------+
                               |
                               v
+------------------------------+
| choose best thought         |
+--------------+---------------+
               |
               v
+------------------------------+
| assistant target             |
| selected thought             |
| blank line                   |
| true subtype label           |
+------------------------------+
```

关键逻辑是：

```python
answer = get_target_label(chosen_sample, task_config)
reasoning = extract_reasoning_text(chosen_sample["posterior_responses"], task_config)
assistant_content = f"{reasoning}\n\n{answer}" if reasoning else answer
build_training_sample(..., prompt_style="final", use_hint=False)
```

最终 final GML mix 的样本形态是：

```text
messages:
  system:
    final prompt, no true label hint

  user:
    <image>
    classification instruction, no true label hint

  assistant:
    selected posterior thought
    blank line
    true subtype label

images:
  [image_path]
```

## final 模型如何训练

full train 的 final 阶段调用 LLaMA-Factory：

```text
+------------------------------+
| BASE_MODEL_PATH              |
| Qwen3-VL-2B-Thinking         |
+--------------+---------------+
               |
               v
+------------------------------+
| LLaMA-Factory SFT            |
| config: final_reasoning_model.yaml |
+--------------+---------------+
               |
               v
+------------------------------+
| FINAL_MODEL_PATH             |
| Variational-Reasoning-Qwen3-VL-2B-GML |
+------------------------------+
```

本质训练命令是：

```text
cd LLaMA-Factory

torchrun src/train.py final_reasoning_model.yaml \
  model_name_or_path=BASE_MODEL_PATH \
  dataset=FINAL_MIX_NAME \
  dataset_dir=FINAL_MIX_DATASET_DIR \
  output_dir=FINAL_MODEL_PATH \
  constant_loss_normalizer=...
```

所以 final 模型不是从 posterior model 继续训练，而是：

```text
base Qwen3-VL
  + final GML mix dataset
  -> final reasoning VLM
```

训练目标是标准 VLM SFT：

```text
input:
  image + final prompt, no true label hint

target:
  selected thought + true subtype label
```

真实 label 应该出现在 assistant target 里，因为 final 模型需要分类监督。关键是不应出现在输入 prompt 里。当前 final GML mix 满足这个条件。

## selected thought 的隐患

虽然 final 模型输入不含 true label hint，但 final target 里的 selected thought 来自 posterior sampling。

而 posterior sampling 使用的是：

```text
image + posterior prompt + true label hint
```

所以隐患是：

```text
final 模型不会直接在输入里看到 label hint，
但它学习的 thought 可能是 posterior 模型在看过 label hint 后生成的解释。
```

如果 posterior thought 确实 grounded 到图像证据，这种 distillation 是有价值的。  
如果 posterior thought 只是围绕已知 label 做合理化解释，final 模型可能学习到不够 grounded 的 reasoning 风格。

这是当前 VLM GML 路线的主要语义风险之一。

## constant_loss_normalizer 的用途

`constant_loss_normalizer` 不是数据集格式转换，也不是训练样本构建。它只是在训练前估算 supervised target 的平均 token 数，然后把这个值传给 LLaMA-Factory。

训练时自定义 SFT loss 会使用：

```text
loss = summed_cross_entropy / (gradient_accumulation_steps * constant_loss_normalizer)
```

因此它影响的是 loss scale，不决定模型看到哪些字段。

## constant_loss_normalizer 的增量修复

旧版 `compute_normalizer.py` 只支持原始 LLM 格式：

```python
prompt = sample["prompt"]
response = sample["response"]
```

但当前 VLM full train 使用的是 ShareGPT 多模态格式：

```text
messages
images
image_path
labels / metadata
```

没有 `prompt` / `response` 字段。这样 full train 会在 normalizer 阶段失败。

现在 `LLaMA-Factory/variational_reasoning/data_process/compute_normalizer.py` 已改成同时支持两种格式：

```text
旧 LLM 格式：
  prompt + response

当前 VLM ShareGPT 格式：
  messages 中非 assistant 内容 -> prompt side
  messages 中 assistant 内容     -> response / supervised target side
```

对于 final GML mix：

```text
system + user messages
  -> prompt_len

assistant message = selected thought + true subtype label
  -> response_len
```

然后仍然调用：

```python
infer_seqlen(prompt_len, response_len, cutoff_len)
```

这样可以沿用训练阶段的截断规则估算 supervised target token 数。

## constant_loss_normalizer 的剩余隐患

当前修复仍是文本级近似：

```text
normalizer 只用 tokenizer 估算 messages 文本 token 长度，
没有用 Qwen-VL processor 完整编码 image + text。
```

这意味着它没有精确计入图像 token，也没有完全复刻 LLaMA-Factory 多模态 processor 的 labels mask。

作为 loss scale 的估计，这通常可以接受，因为 supervised target 主要是 assistant 文本。但它不是严格的多模态 token 级 normalizer。

如果后续要更严格，应改成：

```text
+------------------------------+
| messages + images            |
+--------------+---------------+
               |
               v
+------------------------------+
| Qwen-VL processor / template |
+--------------+---------------+
               |
               v
+------------------------------+
| build input_ids + labels     |
+--------------+---------------+
               |
               v
+------------------------------+
| count labels != -100         |
| after cutoff / truncation    |
+------------------------------+
```

这个版本会更准确，但更慢，也更依赖 LLaMA-Factory 内部数据处理细节。

## 当前 VLM Full Train 的整体数据流

```text
+--------------------------------------+
| prebuilt BreakHis posterior dataset  |
| messages + images                    |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| train posterior VLM                  |
| base Qwen3-VL -> posterior Qwen3-VL  |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| sample posterior thoughts            |
| image + posterior prompt + label hint|
+------------------+-------------------+
                   |
                   +-----------------------------+
                   |                             |
                   v                             v
+--------------------------------------+  +--------------------------------------+
| score with base VLM                  |  | score with posterior VLM             |
| image + final prompt                 |  | image + posterior prompt + label hint|
| target = posterior thought           |  | target = posterior thought           |
+------------------+-------------------+  +------------------+-------------------+
                   |                                         |
                   +---------------------+-------------------+
                                         v
                         +--------------------------------+
                         | build final GML mix            |
                         | final prompt, no input label   |
                         | target = thought + true label  |
                         +----------------+---------------+
                                          |
                                          v
                         +--------------------------------+
                         | train final VLM from base      |
                         +--------------------------------+
```

## 当前结论

当前 full train 的结构是合理的，但它不是原始 LLM GML 的完全等价迁移。

已经完成的关键改进：

1. `initial_think_logps` 不再看 true label hint。
2. final GML mix 输入侧不含 true label hint，输出侧包含真实 label，监督结构合理。
3. `compute_normalizer.py` 已支持 VLM ShareGPT `messages/images` 数据格式，不再只支持旧 LLM `prompt/response`。

仍然需要注意的隐患：

1. full BreakHis posterior dataset 需要在 full train 前用 `create_breakhis_full_dataset.py` 构建；full flat 脚本只检查路径，不会自动重建。
2. selected thought 来自带 true label hint 的 posterior prompt，可能带有后验合理化风格。
3. 当前 GML 分数中的 `initial_think_logps - posterior_logps` 跨了不同 prompt context，需要按 VLM 新语义解释。
4. `constant_loss_normalizer` 当前是文本级近似，没有精确模拟多模态 processor 的 label mask。
