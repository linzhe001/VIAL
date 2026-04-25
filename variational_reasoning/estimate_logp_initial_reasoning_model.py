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
    get_target_label,
    load_dataset_split,
    load_task_config,
    resolve_model_name_or_path,
)


deepspeed.init_distributed(dist_backend=os.environ.get("DEEPSPEED_DIST_BACKEND") or None)


def str_to_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_idx", type=int, required=True)
    parser.add_argument("--posterior_name", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--initial_reasoning_model", type=str, default=DEFAULT_MODEL_PATH)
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
    parser.add_argument(
        "--think_prompt_style",
        type=str,
        choices=("posterior", "final"),
        default="posterior",
        help="Prompt style used when scoring posterior_responses with the initial model.",
    )
    parser.add_argument(
        "--think_use_hint",
        type=str_to_bool,
        default=True,
        help="Whether the initial-model thought scorer may include the true-label hint.",
    )
    return parser.parse_args()


args = parse_args()
clean_posterior_name = Path(args.posterior_name).name
dataset_name = f"{clean_posterior_name}-{args.split_idx}"
posterior_dataset_path = args.posterior_dataset_path or str(DEFAULT_ARTIFACT_ROOT / dataset_name)
hf_dataset = load_dataset_split(posterior_dataset_path, args.posterior_dataset_name)
task_config = load_task_config(args.task_config)
if args.max_samples is not None:
    hf_dataset = hf_dataset.select(range(min(args.max_samples, len(hf_dataset))))

MODEL_NAME = resolve_model_name_or_path(args.initial_reasoning_model)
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


class InitialDataset(Dataset):
    def __init__(self, hf_dataset):
        self.hf_dataset = hf_dataset

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        sample = self.hf_dataset[idx]
        answer = get_target_label(sample, task_config)
        wrapped_answer = f"\\boxed{{{answer}}}"
        encoded = build_full_conversation_encoding(
            sample,
            sample["posterior_responses"],
            processor,
            processor.tokenizer,
            task_config=task_config,
            prompt_style=args.think_prompt_style,
            use_hint=args.think_use_hint,
        )
        answer_encoded = build_full_conversation_encoding(
            sample,
            wrapped_answer,
            processor,
            processor.tokenizer,
            task_config=task_config,
            prompt_style="final",
            use_hint=False,
        )
        input_ids = encoded["full_inputs"]["input_ids"][0]
        attention_mask = encoded["full_inputs"]["attention_mask"][0]
        pixel_values = encoded["full_inputs"].get("pixel_values")
        image_grid_thw = encoded["full_inputs"].get("image_grid_thw")
        answer_ids = answer_encoded["full_inputs"]["input_ids"][0]
        answer_attention_mask = answer_encoded["full_inputs"]["attention_mask"][0]
        answer_pixel_values = answer_encoded["full_inputs"].get("pixel_values")
        answer_image_grid_thw = answer_encoded["full_inputs"].get("image_grid_thw")
        return {
            "prompt_idx": sample.get("prompt_idx", idx),
            "think_input_ids": input_ids,
            "think_attention_mask": attention_mask,
            "think_pixel_values": pixel_values[0] if pixel_values is not None else None,
            "think_image_grid_thw": image_grid_thw[0] if image_grid_thw is not None else None,
            "think_prompt_len": encoded["prompt_len"],
            "think_len": encoded["full_len"] - encoded["prompt_len"],
            "answer_input_ids": answer_ids,
            "answer_attention_mask": answer_attention_mask,
            "answer_pixel_values": answer_pixel_values[0] if answer_pixel_values is not None else None,
            "answer_image_grid_thw": answer_image_grid_thw[0] if answer_image_grid_thw is not None else None,
            "answer_prompt_len": answer_encoded["prompt_len"],
            "answer_len": answer_encoded["full_len"] - answer_encoded["prompt_len"],
        }


def zero_pad_sequences(sequences, value=0):
    max_len = max(len(seq) for seq in sequences)
    return torch.stack([torch.cat([seq, torch.full((max_len - len(seq),), value, dtype=seq.dtype)]) for seq in sequences])


def dynamic_collate_fn(batch):
    pad_token_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    collated = {
        "prompt_idx": [item["prompt_idx"] for item in batch],
        "think_input_ids": zero_pad_sequences([item["think_input_ids"] for item in batch], value=pad_token_id),
        "think_attention_mask": zero_pad_sequences([item["think_attention_mask"] for item in batch], value=0),
        "think_prompt_len": torch.tensor([item["think_prompt_len"] for item in batch]),
        "think_len": torch.tensor([item["think_len"] for item in batch]),
        "answer_input_ids": zero_pad_sequences([item["answer_input_ids"] for item in batch], value=pad_token_id),
        "answer_attention_mask": zero_pad_sequences([item["answer_attention_mask"] for item in batch], value=0),
        "answer_prompt_len": torch.tensor([item["answer_prompt_len"] for item in batch]),
        "answer_len": torch.tensor([item["answer_len"] for item in batch]),
    }
    if batch[0]["think_pixel_values"] is not None:
        collated["think_pixel_values"] = torch.stack([item["think_pixel_values"] for item in batch])
        collated["answer_pixel_values"] = torch.stack([item["answer_pixel_values"] for item in batch])
    if batch[0]["think_image_grid_thw"] is not None:
        collated["think_image_grid_thw"] = torch.stack([item["think_image_grid_thw"] for item in batch])
        collated["answer_image_grid_thw"] = torch.stack([item["answer_image_grid_thw"] for item in batch])
    return collated


dataset = InitialDataset(hf_dataset)
sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False, drop_last=False)
dataloader = DataLoader(dataset, batch_size=1, collate_fn=dynamic_collate_fn, sampler=sampler, num_workers=0, pin_memory=True)


def compute_segment_logprobs(input_ids, attention_mask, prompt_len, segment_len, pixel_values=None, image_grid_thw=None):
    kwargs = {"input_ids": input_ids.to(model_engine.device), "attention_mask": attention_mask.to(model_engine.device)}
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values.to(model_engine.device)
    if image_grid_thw is not None:
        kwargs["image_grid_thw"] = image_grid_thw.to(model_engine.device)
    outputs = model_engine(**kwargs)
    logits = outputs.logits
    shift_logits = logits[..., :-1, :]
    shift_labels = kwargs["input_ids"][..., 1:]
    segment_logits = shift_logits[..., prompt_len - 1 : prompt_len + segment_len - 1, :]
    segment_labels = shift_labels[..., prompt_len - 1 : prompt_len + segment_len - 1]
    segment_log_probs = torch.log_softmax(segment_logits.float(), dim=-1)
    return torch.gather(segment_log_probs, dim=-1, index=segment_labels.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def compute_logprobs():
    think_logps_list = []
    answer_logps_list = []
    for batch in tqdm(dataloader, disable=(dist.get_rank() != 0)):
        prompt_idx = batch["prompt_idx"][0]
        think_logprobs = compute_segment_logprobs(
            batch["think_input_ids"],
            batch["think_attention_mask"],
            batch["think_prompt_len"][0].item(),
            batch["think_len"][0].item(),
            batch.get("think_pixel_values"),
            batch.get("think_image_grid_thw"),
        )
        answer_logprobs = compute_segment_logprobs(
            batch["answer_input_ids"],
            batch["answer_attention_mask"],
            batch["answer_prompt_len"][0].item(),
            batch["answer_len"][0].item(),
            batch.get("answer_pixel_values"),
            batch.get("answer_image_grid_thw"),
        )
        think_logps_list.append((prompt_idx, think_logprobs[0].cpu().numpy().tolist()))
        answer_logps_list.append((prompt_idx, answer_logprobs[0].cpu().numpy().tolist()))
        torch.cuda.empty_cache()
    return think_logps_list, answer_logps_list


local_think_logprobs, local_answer_logprobs = compute_logprobs()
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


def merge_and_sort_logprobs(gathered_logprobs):
    flat = [item for sublist in gathered_logprobs for item in sublist]
    flat.sort(key=lambda x: x[0])
    seen = set()
    merged = []
    for prompt_idx, values in flat:
        if prompt_idx not in seen:
            seen.add(prompt_idx)
            merged.append(values)
    return merged


all_think_logprobs = gather_with_retry(local_think_logprobs)
all_answer_logprobs = gather_with_retry(local_answer_logprobs)
dist.barrier()

if dist.get_rank() == 0:
    hf_dataset = hf_dataset.add_column("think_logps", merge_and_sort_logprobs(all_think_logprobs))
    hf_dataset = hf_dataset.add_column("answer_logps", merge_and_sort_logprobs(all_answer_logprobs))
    datasetdict = datasets.DatasetDict({"train": hf_dataset})
    output_dir = Path(args.output_dir or DEFAULT_ARTIFACT_ROOT / f"{dataset_name}-initial_logps")
    datasetdict.save_to_disk(str(output_dir))
    print(f"saved to local dataset: {output_dir}")
    if args.push_to_hub_repo:
        datasetdict.push_to_hub(args.push_to_hub_repo, private=args.private)
        print(f"Results uploaded to {args.push_to_hub_repo}")

if dist.is_initialized():
    dist.destroy_process_group()
