# Variational Reasoning for Language Models

This is the official repository for the paper [Variational Reasoning for Language Models](https://arxiv.org/pdf/2509.22637).

The repository currently includes data processing, training pipelines, and an evaluation suite. It's initialized from [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and [SkyThought](https://github.com/NovaSky-AI/SkyThought).

## Models and Datasets

| Final Reasoning Model $\pi_\theta$ | Backbone | Initial Reasoning Model $\pi_{\theta_0}$ | Variational Posterior $q_\phi$ | Final Training Dataset |
|:---------|:-----|:----|:------|:------|
| [🤗Variational-Reasoning-4B-Acc](https://huggingface.co/zhouxiangxin/Variational-Reasoning-4B-Acc) | Qwen3-4B-Base | [🤗Initial-Reasoning-4B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-4B) | [🤗Variational-Posterior-PB-4B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PB-4B) | [🤗Variational-Posterior-4B-Acc-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-4B-Acc-mix) |
| [🤗Variational-Reasoning-4B-GML](https://huggingface.co/zhouxiangxin/Variational-Reasoning-4B-GML) | Qwen3-4B-Base | [🤗Initial-Reasoning-4B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-4B) | [🤗Variational-Posterior-PB-4B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PB-4B) | [🤗Variational-Posterior-4B-GML-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-4B-GML-mix) |
| [🤗Variational-Reasoning-8B-Acc](https://huggingface.co/zhouxiangxin/Variational-Reasoning-8B-Acc) | Qwen3-8B-Base | [🤗Initial-Reasoning-8B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-8B) | [🤗Variational-Posterior-PB-8B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PB-8B) | [🤗Variational-Posterior-8B-Acc-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-8B-Acc-mix) |
| [🤗Variational-Reasoning-8B-GML](https://huggingface.co/zhouxiangxin/Variational-Reasoning-8B-GML) | Qwen3-8B-Base | [🤗Initial-Reasoning-8B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-8B) | [🤗Variational-Posterior-PB-8B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PB-8B) | [🤗Variational-Posterior-8B-GML-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-8B-GML-mix) |
| [🤗Variational-Reasoning-PA-7B-Acc](https://huggingface.co/zhouxiangxin/Variational-Reasoning-PA-7B-Acc) | Qwen2.5-7B-Instruct | [🤗Initial-Reasoning-7B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-7B) | [🤗Variational-Posterior-PA-7B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PA-7B) | [🤗Variational-Posterior-PA-7B-Acc-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-PA-7B-Acc-mix) |
| [🤗Variational-Reasoning-PB-7B-Acc](https://huggingface.co/zhouxiangxin/Variational-Reasoning-PB-7B-Acc) | Qwen2.5-7B-Instruct | [🤗Initial-Reasoning-7B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-7B) | [🤗Variational-Posterior-PB-7B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PB-7B) | [🤗Variational-Posterior-PB-7B-Acc-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-PB-7B-Acc-mix) |
| [🤗Variational-Reasoning-PA-7B-GML](https://huggingface.co/zhouxiangxin/Variational-Reasoning-PA-7B-GML) | Qwen2.5-7B-Instruct | [🤗Initial-Reasoning-7B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-7B) | [🤗Variational-Posterior-PA-7B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PA-7B) | [🤗Variational-Posterior-PA-7B-GML-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-PA-7B-GML-mix) |
| [🤗Variational-Reasoning-PB-7B-GML](https://huggingface.co/zhouxiangxin/Variational-Reasoning-PB-7B-GML) | Qwen2.5-7B-Instruct | [🤗Initial-Reasoning-7B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-7B) | [🤗Variational-Posterior-PB-7B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PB-7B) | [🤗Variational-Posterior-PB-7B-GML-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-PB-7B-GML-mix) |
| [🤗Variational-Reasoning-32B-Acc](https://huggingface.co/zhouxiangxin/Variational-Reasoning-32B-Acc) | Qwen2.5-32B-Instruct | [🤗Initial-Reasoning-32B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-32B) | [🤗Variational-Posterior-PA-32B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PA-32B) | [🤗Variational-Posterior-32B-Acc-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-32B-Acc-mix) |
| [🤗Variational-Reasoning-32B-GML](https://huggingface.co/zhouxiangxin/Variational-Reasoning-32B-GML) | Qwen2.5-32B-Instruct | [🤗Initial-Reasoning-32B](https://huggingface.co/zhouxiangxin/Initial-Reasoning-32B) | [🤗Variational-Posterior-PA-32B](https://huggingface.co/zhouxiangxin/Variational-Posterior-PA-32B) | [🤗Variational-Posterior-32B-GML-mix](https://huggingface.co/datasets/zhouxiangxin/Variational-Posterior-32B-GML-mix) |

## 📦 Dependencies

This work uses two separate environments for training and evaluation.  
You can install them as follows:

```bash
# Environment for training with LLaMA-Factory
conda create -n llama_factory python=3.10 -y
conda activate llama_factory
cd LLaMA-Factory
pip install -e ".[torch,metrics,deepspeed]" --no-build-isolation
pip install wandb
conda deactivate

# Environment for evaluation and verification with SkyThought
conda create -n skythought python=3.10 -y
conda activate skythought
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121 \
  --extra-index-url https://pypi.org/simple
cd SkyThought
pip install -e .
cd ..
pip install timeout-decorator==0.5.0
conda deactivate
```

If you bootstrap a repo-local Miniforge or micromamba setup, you can run `source ./activate_envs.sh` before `micromamba activate llama_factory` or `micromamba activate skythought`.

The root-level sampling scripts under `variational_reasoning/` that import `vllm` can be run from the `skythought` environment to avoid forcing the LLaMA-Factory training environment onto a newer PyTorch stack.

## 🔎 Evaluation

You can directly evaluate the provided final reasoning models $\pi_\theta$.

Please refer to `SkyThought/variational_reasoning/eval/eval.sh`.

Notes:
- SkyThought requires `vllm==0.7.0` by default. For Qwen3-based models, please upgrade to `vllm==0.8.4`.

- For 32B models, set `tensor_parallel_size=4`.


## 🚀 Training

We provide scripts to reproduce experiments.

For example, training with **Qwen3-4B-Base** is included; other experiments can be reproduced by changing the model and dataset path.

For the repo-local Qwen3-0.6B setup in this workspace, use the formal output directories under `LLaMA-Factory/output/`:

- `Initial-Reasoning-0.6B`
- `Variational-Posterior-0.6B`
- `Variational-Reasoning-0.6B-GML`

The `_smoke_*` and `_validate_*` directories are only sanity-check runs and should not be used as the default training checkpoints.

### Local 0.6B workflow (recommended)

This is the shortest fully local path currently wired in the repo. It uses the GML estimator for the final dataset because the accuracy-based path still depends on verification code and datasets that are not fully mirrored in this workspace.

Steps 4 and 6 need `Bespoke-Stratos-17k-Reformatted`. If `datasets/Bespoke-Stratos-17k-Reformatted/data/` is missing locally, pass `--bespoke_dataset_name zhouxiangxin/Bespoke-Stratos-17k-Reformatted` to the corresponding command.

If you want a single entrypoint for the whole local GML pipeline, use:

```bash
bash variational_reasoning/run-local-0.6b-gml-pipeline.sh
```

Useful environment overrides:

- `TRAIN_DEEPSPEED_CONFIG=examples/deepspeed/ds_z3_offload_config.json`
- `SEEDS="0 1 2 3 4 5 6 7"`
- `RUN_FINAL_TRAIN=0` to stop after building the GML dataset
- `FORCE_TRAIN=1` to rerun training stages even if model outputs already exist

1. Train the initial reasoning model:

```bash
bash LLaMA-Factory/variational_reasoning/train/train_initial_reasoning_model/launch-local-0.6b.sh
```

2. Train the variational posterior:

```bash
bash LLaMA-Factory/variational_reasoning/train/train_variational_posterior/launch-local-0.6b.sh
```

3. Sample 8 posterior splits with seeds `0..7`:

```bash
bash variational_reasoning/run_vllm_posterior_batch.sh
```

4. Score the sampled posterior thoughts with the initial reasoning model:

```bash
bash variational_reasoning/launch-local-0.6b-estimate-initial-logp.sh \
  --bespoke_dataset_name zhouxiangxin/Bespoke-Stratos-17k-Reformatted
```

5. Score the sampled posterior thoughts with the posterior model itself:

```bash
bash variational_reasoning/launch-local-0.6b-estimate-posterior-logp.sh
```

6. Build the final GML training dataset locally:

```bash
python variational_reasoning/build_data_GML.py \
  --bespoke_dataset_name zhouxiangxin/Bespoke-Stratos-17k-Reformatted
```

This writes a local parquet dataset to `datasets/Variational-Posterior-0.6B-GML-mix`.

7. Recompute the final-stage loss normalizer for the local GML mix:

```bash
cd LLaMA-Factory
python -m variational_reasoning.data_process.compute_normalizer \
  --dataset_path /home/linzhe/variational-reasoning/datasets/Variational-Posterior-0.6B-GML-mix \
  --base_model_name /home/linzhe/variational-reasoning/models/Qwen3-0.6B-Base
cd ..
```

8. Train the final reasoning model, overriding `constant_loss_normalizer` with the value printed in step 7:

```bash
bash LLaMA-Factory/variational_reasoning/train/train_final_reasoning_model/launch-local-0.6b.sh \
  constant_loss_normalizer=<value_from_step_7>
```

If you want DeepSpeed offload for steps 1, 2, or 8, pass a CLI override such as:

```bash
deepspeed=examples/deepspeed/ds_z3_offload_config.json
```

All training scripts assume 2 nodes (2 x 8 H100 GPUs). If using a different number of nodes, adjust `gradient_accumulation_steps` in `LLaMA-Factory/examples/variational_reasoning/*.yaml` accordingly to keep the effective batch size constant.

For some training steps (e.g., 1/2/9 below), you must precompute the value `constant_loss_normalizer` used in `LLaMA-Factory/examples/variational_reasoning/*.yaml`:

```bash
cd LLaMA-Factory
python -m variational_reasoning.data_process.compute_normalizer \
  --dataset_name ${dataset_name} \
  --base_model_name ${base_model_name}
cd ..
```

### 1. Train the initial reasoning model $\pi_{\theta_0}$

Please refer to `LLaMA-Factory/variational_reasoning/train/train_initial_reasoning_model`.

### 2. Train the variational posterior $q_\phi$

Please refer to `LLaMA-Factory/variational_reasoning/train/train_variational_posterior`.

### 3. Sample from the variational posterior $q_\phi$

Run **8 times** with **seeds 0–7**:
```bash
python variational_reasoning/sample_from_variational_posterior.py
  --prompt_template B \
  --model_name "zhouxiangxin/Variational-Posterior-PB-4B" \
  --seed ${seed}
```

### 4. Estimate log likelihood using the initial reasoning model $\pi_{\theta_0}$

Run **8 times** with **split_idx=0–7**: 

```bash
deepspeed --num_gpus 8 --master_port=`bash get_free_port.sh` \
  variational_reasoning/estimate_logp_initial_reasoning_model.py \
  --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
  --initial_reasoning_model "zhouxiangxin/Initial-Reasoning-4B" \
  --split_idx ${split_idx}
```

### 5. Estimate log likelihood using the variational posterior $q_\phi$

Run **8 times** with **split_idx=0–7**: 

```bash
deepspeed --num_gpus 8 --master_port=`bash get_free_port.sh` \
  variational_reasoning/estimate_logp_variational_posterior.py \
  --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
  --split_idx ${split_idx}
```

### 6. Sample from the initial reasoning model $\pi_{\theta_0}$ (Optional, required by accuracy-based estimator)

Run **8 times** with **split_idx=0–7**: 

```bash
python variational_reasoning/sample_from_initial_reasoning_model.py \
  --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
  --initial_reasoning_model "zhouxiangxin/Initial-Reasoning-4B" \
  --split_idx ${split_idx}
```

### 7. Verify (Optional, required by accuracy-based estimator)

Run **8 times** with **dataset_idx=0–7**: 

```bash
python -m variational_reasoning.verify.verify_parallel --dataset_idx ${dataset_idx}
```

### 8. Build the dataset for training the final reasoning model $\pi_\theta$

Choose one of the estimators:
```bash
# option: use an estimator of \pi(Y|x,z) based on geometric mean of token likelihood
python variational_reasoning/build_data_GML.py

# option: use an estimator of \pi(Y|x,z) based on accuracy
python variational_reasoning/build_data_Acc.py
```

### 9. Train the final reasoning model $\pi_\theta$

Please refer to `LLaMA-Factory/variational_reasoning/train/train_final_reasoning_model`.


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
