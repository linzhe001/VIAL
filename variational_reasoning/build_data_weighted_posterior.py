"""Build the weighted posterior training dataset (Algorithm 1 Step 6).

Reads the initial-model samples (with accuracy weights) produced by
sample_from_initial_reasoning_model_vlm.py and builds a weighted SFT dataset
for retraining the variational posterior q_phi.

For each (sample, trace) pair where the accuracy weight w_m > 0:
  - assistant_content = "{thinking_trace}\n\n\\boxed{{{true_label}}}"
  - prompt_style = "posterior", use_hint = True

Traces with w_m == 0 (wrong prediction) are discarded.

The resulting dataset is saved as a local parquet and registered in
LLaMA-Factory's dataset_info.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import datasets
from tqdm.auto import tqdm

from variational_reasoning.breakhis_vlm import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_TASK_CONFIG_PATH,
    build_training_sample,
    extract_reasoning_text,
    get_target_label,
    load_dataset_split,
    load_task_config,
    register_dataset_for_llamafactory,
    save_dataset_as_local_parquet,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build weighted posterior training dataset from initial-model thinking traces."
    )
    parser.add_argument("--samples_path", type=str, required=True,
                        help="Path to the DatasetDict saved by sample_from_initial_reasoning_model_vlm.py")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH))
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    samples = load_dataset_split(args.samples_path, None)
    task_config = load_task_config(args.task_config)

    if args.max_samples is not None:
        samples = samples.select(range(min(args.max_samples, len(samples))))

    kept = 0
    dropped = 0
    rows: list[dict] = []

    for sample in tqdm(samples, desc="build weighted posterior rows"):
        weight = float(sample.get("accuracy_weight", 0.0))
        if weight <= 0.0:
            dropped += 1
            continue

        trace_text = sample.get("trace_text", "")
        reasoning = extract_reasoning_text(trace_text, task_config)
        true_label = get_target_label(sample, task_config)
        wrapped_answer = f"\\boxed{{{true_label}}}"
        assistant_content = f"{reasoning}\n\n{wrapped_answer}" if reasoning else wrapped_answer

        row = build_training_sample(
            sample, assistant_content,
            task_config=task_config,
            prompt_style="posterior",
            use_hint=True,
        )
        row["accuracy_weight"] = weight
        rows.append(row)
        kept += 1

    dataset = datasets.Dataset.from_list(rows)
    datadict = datasets.DatasetDict({"train": dataset})

    output_dir = Path(args.output_dir or DEFAULT_OUTPUT_ROOT / "breakhis_weighted_posterior")
    save_dataset_as_local_parquet(dataset, output_dir)
    print(f"saved {kept} rows to: {output_dir} (dropped {dropped} zero-weight traces)")

    dataset_info_path = register_dataset_for_llamafactory(output_dir)
    print(f"registered in dataset info: {dataset_info_path}")


if __name__ == "__main__":
    main()
