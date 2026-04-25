import argparse
from pathlib import Path

import datasets
import torch
from tqdm.auto import tqdm

from variational_reasoning.breakhis_vlm import (
    DEFAULT_ARTIFACT_ROOT,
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


def parse_split_ids(raw_value: str | None) -> list[int]:
    if not raw_value:
        return []
    return [int(item) for item in raw_value.replace(",", " ").split()]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior_name", type=str, required=True)
    parser.add_argument("--artifacts_root", type=str, default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument("--bespoke_dataset_path", type=str, required=True)
    parser.add_argument("--bespoke_dataset_name", type=str, default=None)
    parser.add_argument("--num_splits", type=int, default=4)
    parser.add_argument("--split_ids", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH))
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--push_to_hub_repo", type=str, default=None)
    parser.add_argument("--private", action="store_true")
    return parser.parse_args()


args = parse_args()
clean_posterior_name = Path(args.posterior_name).name
artifacts_root = Path(args.artifacts_root).expanduser().resolve()
split_ids = parse_split_ids(args.split_ids) or list(range(args.num_splits))

base_dataset = load_dataset_split(args.bespoke_dataset_path, args.bespoke_dataset_name)
task_config = load_task_config(args.task_config)
dataset_list = []
posterior_logp_dataset_list = []
initial_logp_dataset_list = []
for split_idx in split_ids:
    dataset_name = f"{clean_posterior_name}-{split_idx}"
    dataset_list.append(load_dataset_split(str(artifacts_root / dataset_name), None))
    posterior_logp_dataset_list.append(load_dataset_split(str(artifacts_root / f"{dataset_name}-posterior_logps"), None))
    initial_logp_dataset_list.append(load_dataset_split(str(artifacts_root / f"{dataset_name}-initial_logps"), None))

if args.max_samples is not None:
    limited_size = min(
        args.max_samples,
        len(base_dataset),
        *(len(dataset) for dataset in dataset_list),
        *(len(dataset) for dataset in posterior_logp_dataset_list),
        *(len(dataset) for dataset in initial_logp_dataset_list),
    )
    base_dataset = base_dataset.select(range(limited_size))
    dataset_list = [dataset.select(range(limited_size)) for dataset in dataset_list]
    posterior_logp_dataset_list = [dataset.select(range(limited_size)) for dataset in posterior_logp_dataset_list]
    initial_logp_dataset_list = [dataset.select(range(limited_size)) for dataset in initial_logp_dataset_list]


selected_rows = []
dropped_samples = 0
for sample_idx in tqdm(range(len(base_dataset)), desc="select best posterior sample"):
    candidate_scores = []
    for dataset_idx in range(len(dataset_list)):
        sample = dataset_list[dataset_idx][sample_idx]
        posterior_logps = torch.tensor(posterior_logp_dataset_list[dataset_idx][sample_idx]["response_logps"])
        initial_think_logps = torch.tensor(initial_logp_dataset_list[dataset_idx][sample_idx]["think_logps"])
        initial_answer_logps = torch.tensor(initial_logp_dataset_list[dataset_idx][sample_idx]["answer_logps"])
        shared_think_len = min(len(posterior_logps), len(initial_think_logps))
        if shared_think_len == 0 or shared_think_len >= 28000:
            continue
        think_logp_diff = (initial_think_logps[:shared_think_len] - posterior_logps[:shared_think_len]).mean()
        candidate_scores.append((initial_answer_logps.mean().item() + think_logp_diff.item(), dataset_idx))

    if candidate_scores:
        candidate_scores.sort(key=lambda x: x[0], reverse=True)
        chosen_idx = candidate_scores[0][1]
        chosen_sample = dataset_list[chosen_idx][sample_idx]
        answer = get_target_label(chosen_sample, task_config)
        reasoning = extract_reasoning_text(chosen_sample["posterior_responses"], task_config)
        wrapped_answer = f"\\boxed{{{answer}}}"
        assistant_content = f"{reasoning}\n\n{wrapped_answer}" if reasoning else wrapped_answer
        selected_rows.append(
            build_training_sample(chosen_sample, assistant_content, task_config=task_config, prompt_style="final", use_hint=False)
            | {"source": chosen_idx}
        )
    else:
        dropped_samples += 1


dataset = datasets.Dataset.from_list(selected_rows)
datadict = datasets.DatasetDict({"train": dataset})
output_dir = Path(args.output_dir or DEFAULT_OUTPUT_ROOT / "breakhis_variational_gml_mix")
save_dataset_as_local_parquet(dataset, output_dir)
print(f"saved to local dataset: {output_dir}")
print(f"selected rows: {len(selected_rows)}, dropped rows without valid posterior candidates: {dropped_samples}")
dataset_info_path = register_dataset_for_llamafactory(output_dir)
print(f"registered in dataset info: {dataset_info_path}")

if args.push_to_hub_repo:
    datadict.push_to_hub(args.push_to_hub_repo, private=args.private)
    print(f"Results uploaded to {args.push_to_hub_repo}")
