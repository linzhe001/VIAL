import argparse
import os
import random
import time
from pathlib import Path

import datasets
import deepspeed
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoModelForVision2Seq, AutoProcessor

from variational_reasoning.breakhis_vlm import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_IMAGE_MIN_PIXELS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TASK_CONFIG_PATH,
    build_full_conversation_encoding,
    load_dataset_split,
    load_task_config,
    resolve_model_name_or_path,
)


deepspeed.init_distributed(dist_backend=os.environ.get("DEEPSPEED_DIST_BACKEND") or None)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_idx", type=int, required=True)
    parser.add_argument("--posterior_name", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--posterior_dataset_path", type=str, default=None)
    parser.add_argument("--posterior_dataset_name", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--push_to_hub_repo", type=str, default=None)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--image_max_pixels", type=int, default=DEFAULT_IMAGE_MAX_PIXELS)
    parser.add_argument("--image_min_pixels", type=int, default=DEFAULT_IMAGE_MIN_PIXELS)
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH))
    return parser.parse_args()


args = parse_args()
clean_posterior_name = Path(args.posterior_name).name
dataset_name = f"{clean_posterior_name}-{args.split_idx}"
posterior_dataset_path = args.posterior_dataset_path or str(DEFAULT_ARTIFACT_ROOT / dataset_name)
hf_dataset = load_dataset_split(posterior_dataset_path, args.posterior_dataset_name)
task_config = load_task_config(args.task_config)
if args.max_samples is not None:
    hf_dataset = hf_dataset.select(range(min(args.max_samples, len(hf_dataset))))

MODEL_NAME = resolve_model_name_or_path(args.posterior_name)
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

try:
    model = AutoModelForImageTextToText.from_pretrained(MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16).eval()
except Exception:
    model = AutoModelForVision2Seq.from_pretrained(MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16).eval()


deepspeed_config = {
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 1,
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "cpu"},
        "offload_param": {"device": "cpu"},
        "stage3_max_live_parameters": 1e9,
        "stage3_prefetch_bucket_size": 5e8,
        "contiguous_gradients": True,
        "overlap_comm": True,
    },
    "bf16": {"enabled": True},
    "steps_per_print": 50,
}
deepspeed_config["train_batch_size"] = dist.get_world_size()
model_engine, _, _, _ = deepspeed.initialize(args=args, model=model, model_parameters=model.parameters(), config=deepspeed_config)


class PosteriorDataset(Dataset):
    def __init__(self, hf_dataset):
        self.hf_dataset = hf_dataset

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        sample = self.hf_dataset[idx]
        encoded = build_full_conversation_encoding(
            sample,
            sample["posterior_responses"],
            processor,
            processor.tokenizer,
            task_config=task_config,
            prompt_style="posterior",
            use_hint=True,
        )
        input_ids = encoded["full_inputs"]["input_ids"][0]
        attention_mask = encoded["full_inputs"]["attention_mask"][0]
        pixel_values = encoded["full_inputs"].get("pixel_values")
        image_grid_thw = encoded["full_inputs"].get("image_grid_thw")
        return {
            "prompt_idx": sample.get("prompt_idx", idx),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values[0] if pixel_values is not None else None,
            "image_grid_thw": image_grid_thw[0] if image_grid_thw is not None else None,
            "prompt_len": encoded["prompt_len"],
            "response_len": encoded["full_len"] - encoded["prompt_len"],
        }


def zero_pad_sequences(sequences, value=0):
    max_len = max(len(seq) for seq in sequences)
    return torch.stack([torch.cat([seq, torch.full((max_len - len(seq),), value, dtype=seq.dtype)]) for seq in sequences])


def dynamic_collate_fn(batch):
    pad_token_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    collated = {
        "prompt_idx": [item["prompt_idx"] for item in batch],
        "input_ids": zero_pad_sequences([item["input_ids"] for item in batch], value=pad_token_id),
        "attention_mask": zero_pad_sequences([item["attention_mask"] for item in batch], value=0),
        "prompt_len": torch.tensor([item["prompt_len"] for item in batch]),
        "response_len": torch.tensor([item["response_len"] for item in batch]),
    }
    if batch[0]["pixel_values"] is not None:
        collated["pixel_values"] = torch.stack([item["pixel_values"] for item in batch])
    if batch[0]["image_grid_thw"] is not None:
        collated["image_grid_thw"] = torch.stack([item["image_grid_thw"] for item in batch])
    return collated


dataset = PosteriorDataset(hf_dataset)
sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False, drop_last=False)
dataloader = DataLoader(dataset, batch_size=1, collate_fn=dynamic_collate_fn, sampler=sampler, num_workers=0, pin_memory=True)


@torch.no_grad()
def compute_logprobs():
    response_logps_list = []
    for batch in tqdm(dataloader, disable=(dist.get_rank() != 0)):
        input_ids = batch["input_ids"].to(model_engine.device)
        attention_mask = batch["attention_mask"].to(model_engine.device)
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "pixel_values" in batch:
            kwargs["pixel_values"] = batch["pixel_values"].to(model_engine.device)
        if "image_grid_thw" in batch:
            kwargs["image_grid_thw"] = batch["image_grid_thw"].to(model_engine.device)

        outputs = model_engine(**kwargs)
        logits = outputs.logits
        prompt_idx = batch["prompt_idx"][0]
        prompt_len = batch["prompt_len"][0].item()
        response_len = batch["response_len"][0].item()
        shift_logits = logits[..., :-1, :]
        shift_labels = input_ids[..., 1:]
        response_logits = shift_logits[..., prompt_len - 1 : prompt_len + response_len - 1, :]
        response_labels = shift_labels[..., prompt_len - 1 : prompt_len + response_len - 1]
        response_log_probs = torch.log_softmax(response_logits.float(), dim=-1)
        response_logprobs = torch.gather(response_log_probs, dim=-1, index=response_labels.unsqueeze(-1)).squeeze(-1)
        response_logps_list.append((prompt_idx, response_logprobs[0].cpu().numpy().tolist()))
        torch.cuda.empty_cache()
    return response_logps_list


local_logprobs = compute_logprobs()
dist.barrier()


def gather_with_retry(local_data):
    world_size = dist.get_world_size()
    gathered_data = [None] * world_size
    attempt = 0
    while attempt < 3:
        try:
            dist.barrier()
            dist.gather_object(local_data, gathered_data if dist.get_rank() == 0 else None, dst=0)
            return gathered_data
        except RuntimeError as exc:
            if "NCCL Error" not in str(exc):
                raise
            attempt += 1
            if attempt >= 3:
                raise
            time.sleep(max(0.1, (2 ** (attempt - 1)) + random.uniform(-0.5, 0.5)))
    return gathered_data


all_logprobs = gather_with_retry(local_logprobs)
dist.barrier()

if dist.get_rank() == 0:
    flat_logprobs = [item for sublist in all_logprobs for item in sublist]
    flat_logprobs.sort(key=lambda x: x[0])
    seen = set()
    merged = []
    for prompt_idx, values in flat_logprobs:
        if prompt_idx not in seen:
            seen.add(prompt_idx)
            merged.append(values)
    hf_dataset = hf_dataset.add_column("response_logps", merged)
    datasetdict = datasets.DatasetDict({"train": hf_dataset})
    output_dir = Path(args.output_dir or DEFAULT_ARTIFACT_ROOT / f"{dataset_name}-posterior_logps")
    datasetdict.save_to_disk(str(output_dir))
    print(f"saved to local dataset: {output_dir}")
    if args.push_to_hub_repo:
        datasetdict.push_to_hub(args.push_to_hub_repo, private=args.private)
        print(f"Results uploaded to {args.push_to_hub_repo}")

if dist.is_initialized():
    dist.destroy_process_group()
