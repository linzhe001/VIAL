"""
Usage:
python -m variational_reasoning.data_process.compute_normalizer --dataset_name zhouxiangxin/Variational-Posterior-4B-Acc-mix --base_model_name Qwen/Qwen3-4B-Base
"""

import argparse
from pathlib import Path
from typing import Any

import datasets
import numpy as np
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from src.llamafactory.data.processor.processor_utils import infer_seqlen


def load_dataset_split(local_path: str | None, dataset_name: str | None, split: str = "train"):
    if local_path:
        dataset_path = Path(local_path).expanduser().resolve()
        if (dataset_path / "dataset_dict.json").exists() or (dataset_path / "state.json").exists():
            loaded = datasets.load_from_disk(str(dataset_path))
            return loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded

        if dataset_path.is_file() and dataset_path.suffix == ".parquet":
            return datasets.load_dataset("parquet", data_files=str(dataset_path), split=split)

        data_dir = dataset_path / "data" if (dataset_path / "data").exists() else dataset_path
        if data_dir.exists() and any(data_dir.glob("*.parquet")):
            return datasets.load_dataset("parquet", data_dir=str(data_dir), split=split)

    if not dataset_name:
        raise ValueError("Either --dataset_path or --dataset_name must be provided.")

    return datasets.load_dataset(dataset_name, split=split)


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def extract_prompt_response(sample: dict[str, Any]) -> tuple[str, str]:
    if "prompt" in sample and "response" in sample:
        return str(sample["prompt"]), str(sample["response"])

    messages = sample.get("messages")
    if messages is None:
        raise KeyError("Sample must contain either `prompt`/`response` or `messages`.")

    prompt_parts = []
    response_parts = []
    for message in messages:
        role = str(message.get("role", "")).lower() if isinstance(message, dict) else ""
        content = content_to_text(message.get("content") if isinstance(message, dict) else message)
        if not content:
            continue
        if role == "assistant":
            response_parts.append(content)
        else:
            prompt_parts.append(content)

    response = "\n".join(response_parts).strip()
    if not response:
        raise ValueError("ShareGPT-style sample has no assistant message to normalize.")

    return "\n".join(prompt_parts).strip(), response


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def main():
    parser = argparse.ArgumentParser(description="Compute normalizer for supervised response lengths")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="zhouxiangxin/Variational-Posterior-4B-Acc-mix",
        help="Name of the dataset to process.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Local dataset directory. If provided, this takes precedence over --dataset_name.",
    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="Qwen/Qwen3-4B-Base",
        help="Name or path of the base model tokenizer.",
    )
    parser.add_argument(
        "--cutoff_len",
        type=int,
        default=16384,
        help="Cutoff length used to match the training-time truncation policy.",
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on the number of samples to process.")
    args = parser.parse_args()

    ds = load_dataset_split(args.dataset_path, args.dataset_name)
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name, trust_remote_code=True)
    cutoff_len = args.cutoff_len

    all_response_token_len = []
    for sample in tqdm(ds):
        prompt, response = extract_prompt_response(sample)
        prompt_len = count_tokens(tokenizer, prompt)
        response_len = count_tokens(tokenizer, response)
        _, response_len = infer_seqlen(prompt_len, response_len, cutoff_len)
        all_response_token_len.append(response_len)

    if not all_response_token_len:
        raise ValueError("Cannot compute constant loss normalizer from an empty dataset.")

    print(args.dataset_path or args.dataset_name)
    if args.max_samples is not None:
        print(f"max samples: {len(ds)}")
    print(f"cutoff len: {cutoff_len}")
    print(f"constant loss normalizer: {np.mean(all_response_token_len)}")


if __name__ == "__main__":
    main()
