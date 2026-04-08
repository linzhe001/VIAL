#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_CACHE_DIR = ROOT_DIR / ".cache"
LOCAL_HF_DIR = LOCAL_CACHE_DIR / "huggingface"

os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE_DIR))
os.environ.setdefault("HF_HOME", str(LOCAL_HF_DIR))
os.environ.setdefault("HF_DATASETS_CACHE", str(LOCAL_HF_DIR / "datasets"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(LOCAL_HF_DIR / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(LOCAL_HF_DIR / "transformers"))
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_CACHE_DIR / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LLAMA_FACTORY_SRC = ROOT_DIR / "LLaMA-Factory" / "src"
if str(LLAMA_FACTORY_SRC) not in sys.path:
    sys.path.insert(0, str(LLAMA_FACTORY_SRC))

from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import get_train_args
from llamafactory.model import load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the initial-stage dataset token lengths with the same tokenizer and "
            "LLaMA-Factory preprocessing as the training pipeline, without truncating to cutoff_len."
        )
    )
    parser.add_argument(
        "--model_name_or_path",
        type=Path,
        default=ROOT_DIR / "models" / "Qwen3-0.6B-Base",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Bespoke-Stratos-17k-Reasoning-4096",
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=ROOT_DIR / "datasets",
    )
    parser.add_argument(
        "--template",
        type=str,
        default="empty",
    )
    parser.add_argument(
        "--cutoff_len",
        type=int,
        default=1_000_000,
        help="A large cutoff to avoid truncation while still using the same preprocessing path.",
    )
    parser.add_argument(
        "--preprocessing_num_workers",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--bin_width",
        type=int,
        default=100,
        help="Histogram bin width in tokens.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=ROOT_DIR / "artifacts" / "dataset_length_stats" / "initial_stage",
    )
    return parser.parse_args()


def build_trainset(args: argparse.Namespace):
    train_args = dict(
        stage="sft",
        model_name_or_path=str(args.model_name_or_path),
        dataset=args.dataset,
        dataset_dir=str(args.dataset_dir),
        template=args.template,
        cutoff_len=args.cutoff_len,
        preprocessing_num_workers=args.preprocessing_num_workers,
        output_dir=str(args.output_dir / "_tmp_train_output"),
        overwrite_cache=True,
        overwrite_output_dir=True,
        do_train=True,
    )
    model_args, data_args, training_args, _, _ = get_train_args(train_args)
    tokenizer_module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, "sft", **tokenizer_module)
    return dataset_module["train_dataset"]


def summarize_lengths(lengths: np.ndarray) -> dict[str, float | int]:
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    summary: dict[str, float | int] = {
        "num_samples": int(lengths.size),
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
        "std": float(lengths.std()),
    }
    for p in percentiles:
        summary[f"p{p}"] = float(np.percentile(lengths, p))
    return summary


def plot_histogram(lengths: np.ndarray, summary: dict[str, float | int], output_path: Path, bin_width: int) -> None:
    max_len = int(lengths.max())
    upper = ((max_len // bin_width) + 1) * bin_width
    bins = np.arange(0, upper + bin_width, bin_width)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.hist(lengths, bins=bins, color="#2a6f97", edgecolor="white", linewidth=0.5)
    ax.axvline(summary["mean"], color="#d62828", linestyle="--", linewidth=1.4, label=f"mean = {summary['mean']:.1f}")
    ax.axvline(summary["p50"], color="#1b4332", linestyle="-.", linewidth=1.4, label=f"median = {summary['p50']:.1f}")
    ax.set_title("Initial-stage dataset length distribution")
    ax.set_xlabel("Token length before truncation")
    ax.set_ylabel("Sample count")
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    stat_text = "\n".join(
        [
            f"n = {summary['num_samples']}",
            f"min = {summary['min']}",
            f"p90 = {summary['p90']:.1f}",
            f"p95 = {summary['p95']:.1f}",
            f"p99 = {summary['p99']:.1f}",
            f"max = {summary['max']}",
        ]
    )
    ax.text(
        0.98,
        0.98,
        stat_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_HF_DIR.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trainset = build_trainset(args)
    lengths = np.asarray([len(input_ids) for input_ids in trainset["input_ids"]], dtype=np.int32)
    summary = summarize_lengths(lengths)

    summary_path = args.output_dir / "summary.json"
    histogram_path = args.output_dir / "length_histogram.png"
    lengths_path = args.output_dir / "lengths.npy"

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    np.save(lengths_path, lengths)
    plot_histogram(lengths, summary, histogram_path, args.bin_width)

    print(json.dumps(
        {
            "summary_path": str(summary_path),
            "histogram_path": str(histogram_path),
            "lengths_path": str(lengths_path),
            **summary,
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
