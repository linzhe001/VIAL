#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd
from transformers import AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter the initial-stage reasoning dataset by prompt_tokens + response_tokens, "
            "keeping only rows whose total token count is within the given threshold."
        )
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=ROOT_DIR / "datasets",
    )
    parser.add_argument(
        "--source_dataset_name",
        type=str,
        default="Bespoke-Stratos-17k-Reasoning",
    )
    parser.add_argument(
        "--output_dataset_name",
        type=str,
        default="Bespoke-Stratos-17k-Reasoning-4096",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=Path,
        default=ROOT_DIR / "models" / "Qwen3-0.6B-Base",
    )
    parser.add_argument(
        "--max_total_tokens",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output dataset directory if it already exists.",
    )
    return parser.parse_args()


def find_data_files(dataset_data_dir: Path) -> list[Path]:
    files = sorted(dataset_data_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_data_dir}.")
    return files


def load_dataframe(parquet_files: Iterable[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in parquet_files]
    return pd.concat(frames, ignore_index=True)


def longest_common_prefix(values: list[str]) -> str:
    if not values:
        return ""

    prefix = values[0]
    for value in values[1:]:
        limit = min(len(prefix), len(value))
        idx = 0
        while idx < limit and prefix[idx] == value[idx]:
            idx += 1
        prefix = prefix[:idx]
        if not prefix:
            break
    return prefix


def longest_common_suffix(values: list[str]) -> str:
    reversed_values = [value[::-1] for value in values]
    return longest_common_prefix(reversed_values)[::-1]


def register_dataset(dataset_info_path: Path, dataset_name: str, file_name: str) -> None:
    dataset_info = json.loads(dataset_info_path.read_text())
    dataset_info[dataset_name] = {
        "file_name": file_name,
        "split": "train",
        "columns": {
            "prompt": "prompt",
            "response": "response",
        },
    }
    dataset_info_path.write_text(json.dumps(dataset_info, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()

    source_dataset_dir = args.dataset_dir / args.source_dataset_name
    source_data_dir = source_dataset_dir / "data"
    output_dataset_dir = args.dataset_dir / args.output_dataset_name
    output_data_dir = output_dataset_dir / "data"
    dataset_info_path = args.dataset_dir / "dataset_info.json"

    parquet_files = find_data_files(source_data_dir)
    df = load_dataframe(parquet_files)
    if "prompt" not in df.columns or "response" not in df.columns:
        raise ValueError("Expected `prompt` and `response` columns in the source dataset.")

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_path), trust_remote_code=True)

    prompt_values = df["prompt"].astype(str).tolist()
    response_values = df["response"].astype(str).tolist()
    common_prompt_prefix = longest_common_prefix(prompt_values)
    common_prompt_suffix = longest_common_suffix(prompt_values)

    prompt_token_lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in prompt_values]
    response_token_lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in response_values]
    total_token_lengths = [p + r for p, r in zip(prompt_token_lengths, response_token_lengths)]

    filtered_df = df.copy()
    filtered_df["prompt_tokens"] = prompt_token_lengths
    filtered_df["response_tokens"] = response_token_lengths
    filtered_df["total_tokens"] = total_token_lengths
    kept_mask = filtered_df["total_tokens"] <= args.max_total_tokens
    kept_df = filtered_df.loc[kept_mask, df.columns]

    if output_dataset_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dataset_dir} already exists. Use --overwrite to replace it.")
        shutil.rmtree(output_dataset_dir)

    output_data_dir.mkdir(parents=True, exist_ok=True)
    output_parquet_path = output_data_dir / "train-00000-of-00001.parquet"
    kept_df.to_parquet(output_parquet_path, index=False)

    register_dataset(
        dataset_info_path=dataset_info_path,
        dataset_name=args.output_dataset_name,
        file_name=f"{args.output_dataset_name}/data",
    )

    summary = {
        "source_dataset_name": args.source_dataset_name,
        "output_dataset_name": args.output_dataset_name,
        "source_rows": int(len(df)),
        "kept_rows": int(kept_mask.sum()),
        "removed_rows": int((~kept_mask).sum()),
        "keep_ratio": float(kept_mask.mean()),
        "max_total_tokens": args.max_total_tokens,
        "common_prompt_prefix_chars": len(common_prompt_prefix),
        "common_prompt_prefix_tokens": len(tokenizer.encode(common_prompt_prefix, add_special_tokens=False)),
        "common_prompt_suffix_chars": len(common_prompt_suffix),
        "common_prompt_suffix_tokens": len(tokenizer.encode(common_prompt_suffix, add_special_tokens=False)),
        "max_prompt_tokens_kept": int(filtered_df.loc[kept_mask, "prompt_tokens"].max()) if kept_mask.any() else 0,
        "max_response_tokens_kept": int(filtered_df.loc[kept_mask, "response_tokens"].max()) if kept_mask.any() else 0,
        "max_total_tokens_kept": int(filtered_df.loc[kept_mask, "total_tokens"].max()) if kept_mask.any() else 0,
        "output_parquet_path": str(output_parquet_path),
    }

    (output_dataset_dir / "common_prompt_prefix.txt").write_text(common_prompt_prefix)
    (output_dataset_dir / "common_prompt_suffix.txt").write_text(common_prompt_suffix)
    (output_dataset_dir / "filter_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
