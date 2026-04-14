"""
Usage:
python -m variational_reasoning.data_process.compute_normalizer --dataset_name zhouxiangxin/Variational-Posterior-4B-Acc-mix --base_model_name Qwen/Qwen3-4B-Base
"""

import argparse
from pathlib import Path

import datasets  
from transformers import AutoTokenizer
import numpy as np
from tqdm.auto import tqdm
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

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Compute normalizer for response lengths')
    parser.add_argument('--dataset_name', type=str, default="zhouxiangxin/Variational-Posterior-4B-Acc-mix",
                        help='Name of the dataset to process')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Local dataset directory. If provided, this takes precedence over --dataset_name.')
    parser.add_argument('--base_model_name', type=str, default="Qwen/Qwen3-4B-Base",
                        help='Name of the base model to use for tokenization')
    parser.add_argument('--cutoff_len', type=int, default=16384,
                        help='Cutoff length used to match the training-time truncation policy.')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Optional cap on the number of samples to process.')
    
    args = parser.parse_args()

    # Load dataset
    ds = load_dataset_split(args.dataset_path, args.dataset_name)
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)

    cutoff_len = args.cutoff_len

    all_response_token_len = []
    for sample in tqdm(ds):
        prompt = sample['prompt']
        response = sample['response']
        prompt_len = len(tokenizer.encode(prompt))
        response_len = len(tokenizer.encode(response))

        prompt_len, response_len = infer_seqlen(prompt_len, response_len, cutoff_len)

        all_response_token_len.append(response_len)

    print(args.dataset_path or args.dataset_name)
    if args.max_samples is not None:
        print(f'max samples: {len(ds)}')
    print(f'cutoff len: {cutoff_len}')
    print(f'constant loss normalizer: {np.mean(all_response_token_len)}')

if __name__ == "__main__":
    main()
