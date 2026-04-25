"""Evaluate BreaKHis VLM subtype classification accuracy.

Uses vLLM for multimodal batch inference with the ``eval`` prompt style from the
task config (magnification hint provided, no label hint).  Splits the dataset
into train / test at the patient level using the official BreaKHis convention
(80 / 20 ratio, stratified by subtype, fixed seed for reproducibility).

Outputs per-sample predictions (parquet) and aggregated metrics (JSON).

Usage example (smoke test):
    /autodl-fs/data/envs/verl/bin/python variational_reasoning/evaluate_breakhis_vlm.py \
        --model_path /root/VIAL/models/Qwen3-VL-2B-Thinking \
        --dataset_path /autodl-fs/data/datasets/breakhis_variational_posterior \
        --max_samples 4 \
        --output_dir /autodl-fs/data/output/eval/breakhis_vlm/smoke_base
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any

import datasets

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import vllm
except ImportError as exc:
    vllm = None
    VLLM_IMPORT_ERROR = exc
else:
    VLLM_IMPORT_ERROR = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from variational_reasoning.breakhis_vlm import (
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_IMAGE_MIN_PIXELS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TASK_CONFIG_PATH,
    build_prompt_messages,
    extract_thought_prefix_until_end_think,
    get_allowed_labels,
    get_target_label,
    load_dataset_split,
    load_qwen_vl_runtime,
    load_task_config,
    open_images,
    parse_target_label,
    resolve_images,
    resolve_model_name_or_path,
    to_processor_messages,
)


KEEP_END_THINK_TAG = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BreaKHis VLM subtype classification accuracy."
    )
    parser.add_argument(
        "--model_path", type=str, default=DEFAULT_MODEL_PATH,
        help="Path or HF hub id of the model to evaluate.",
    )
    parser.add_argument(
        "--dataset_path", type=str,
        default="/autodl-fs/data/datasets/breakhis_variational_posterior",
        help="Path to the BreaKHis dataset (local Disk or Parquet).",
    )
    parser.add_argument(
        "--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH),
        help="Path to breakhis_task_config.yaml.",
    )
    parser.add_argument(
        "--prompt_style", type=str, default="eval",
        help="Prompt style from task config (posterior, final, or eval).",
    )
    parser.add_argument(
        "--use_hint", action="store_true",
        help="Include the true label hint in the prompt. "
             "Required for posterior-style evaluation (matches posterior training). "
             "Must be omitted for final-style evaluation.",
    )
    parser.add_argument(
        "--data_split", type=str, default="test",
        help="Which pre-computed split to evaluate (train, test, reserved). Default 'test'. "
             "When set, --test_ratio is ignored.",
    )
    parser.add_argument(
        "--test_ratio", type=float, default=0.2,
        help="[DEPRECATED when using --data_split] Fraction of patients reserved for testing.",
    )
    parser.add_argument(
        "--split_seed", type=int, default=42,
        help="Random seed for patient-level train/test splitting.",
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Limit number of test samples (for smoke tests).",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=4096,
        help="Max generation tokens per sample.",
    )
    parser.add_argument(
        "--tensor_parallel_size", type=int, default=1,
    )
    parser.add_argument(
        "--gpu_memory_utilization", type=float, default=0.9,
    )
    parser.add_argument(
        "--image_max_pixels", type=int, default=DEFAULT_IMAGE_MAX_PIXELS,
    )
    parser.add_argument(
        "--image_min_pixels", type=int, default=DEFAULT_IMAGE_MIN_PIXELS,
    )
    parser.add_argument(
        "--limit_mm_per_prompt", type=str, default='{"image": 1}',
    )
    parser.add_argument(
        "--enforce_eager", action="store_true",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Number of samples per vLLM generate call. 0 = all at once. Default 64.",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature. 0.0 = greedy (default for eval).",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory to write predictions.parquet and eval_results.json.",
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="Skip if eval_results.json already exists in output_dir.",
    )
    parser.add_argument(
        "--train_only_split", action="store_true",
        help="Output the train split (patients not in test) instead of test.",
    )
    return parser.parse_args()


def patient_level_split(
    dataset: datasets.Dataset,
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split sample indices into train/test at the patient level, stratified by subtype.

    Returns (train_indices, test_indices) as sorted lists of integer indices into
    the dataset.
    """
    rng = random.Random(seed)

    # Group sample indices by (subtype_label, patient_or_core_id)
    patient_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx in range(len(dataset)):
        sample = dataset[idx]
        subtype = str(sample.get("subtype_label", "unknown"))
        patient_id = str(sample.get("patient_or_core_id", f"unknown_{idx}"))
        patient_groups[(subtype, patient_id)].append(idx)

    # Stratified patient selection: for each subtype, pick ~test_ratio patients
    subtype_patients: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for (subtype, patient_id), indices in patient_groups.items():
        subtype_patients[subtype].append((patient_id, indices))

    train_indices: list[int] = []
    test_indices: list[int] = []

    for subtype in sorted(subtype_patients.keys()):
        patients = subtype_patients[subtype]
        # Sort for deterministic shuffling
        patients_sorted = sorted(patients, key=lambda x: x[0])
        patient_order = [p[0] for p in patients_sorted]
        rng.shuffle(patient_order)

        n_test = max(1, round(len(patient_order) * test_ratio))
        test_patient_set = set(patient_order[:n_test])

        for patient_id, indices in patients_sorted:
            if patient_id in test_patient_set:
                test_indices.extend(indices)
            else:
                train_indices.extend(indices)

    return sorted(train_indices), sorted(test_indices)


def compute_metrics(
    predictions: list[dict[str, Any]],
    allowed_labels: set[str],
) -> dict[str, Any]:
    """Compute classification metrics from per-sample prediction records."""
    n_total = len(predictions)
    if n_total == 0:
        return {"n_total": 0}

    # Overall accuracy
    n_correct = sum(1 for p in predictions if p["correct"])
    overall_acc = n_correct / n_total

    # Per-subtype accuracy
    subtype_groups: dict[str, list[bool]] = defaultdict(list)
    binary_groups: dict[str, list[bool]] = defaultdict(list)
    mag_groups: dict[str, list[bool]] = defaultdict(list)

    benign_labels = {"adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma"}

    for p in predictions:
        subtype_groups[p["true_label"]].append(p["correct"])
        mag_groups[p["magnification"]].append(p["correct"])
        binary = "benign" if p["true_label"] in benign_labels else "malignant"
        binary_groups[binary].append(p["correct"])

    subtype_acc = {}
    for label in sorted(subtype_groups.keys()):
        corrs = subtype_groups[label]
        subtype_acc[label] = {
            "accuracy": sum(corrs) / len(corrs),
            "correct": sum(corrs),
            "total": len(corrs),
        }

    binary_acc = {}
    for label in sorted(binary_groups.keys()):
        corrs = binary_groups[label]
        binary_acc[label] = {
            "accuracy": sum(corrs) / len(corrs),
            "correct": sum(corrs),
            "total": len(corrs),
        }

    mag_acc = {}
    for mag in sorted(mag_groups.keys()):
        corrs = mag_groups[mag]
        mag_acc[mag] = {
            "accuracy": sum(corrs) / len(corrs),
            "correct": sum(corrs),
            "total": len(corrs),
        }

    # Invalid predictions (model output did not match any allowed label)
    n_invalid = sum(1 for p in predictions if p["predicted_label"] is None)

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "overall_accuracy": overall_acc,
        "n_invalid_predictions": n_invalid,
        "invalid_rate": n_invalid / n_total,
        "subtype_accuracy": subtype_acc,
        "binary_accuracy": binary_acc,
        "magnification_accuracy": mag_acc,
    }


def print_summary_table(results: dict[str, Any], model_name: str) -> None:
    """Print a human-readable summary of evaluation results."""
    print(f"\n{'='*60}")
    print(f"  Evaluation Summary: {model_name}")
    print(f"{'='*60}")
    print(f"  Total samples : {results['n_total']}")
    print(f"  Correct       : {results['n_correct']}")
    print(f"  Overall Acc   : {results['overall_accuracy']:.4f}")
    print(f"  Invalid pred  : {results['n_invalid_predictions']} ({results['invalid_rate']:.2%})")

    print(f"\n  {'Subtype':<25s} {'Acc':>8s} {'Correct':>8s} {'Total':>8s}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    for label, info in results["subtype_accuracy"].items():
        print(f"  {label:<25s} {info['accuracy']:>8.4f} {info['correct']:>8d} {info['total']:>8d}")

    print(f"\n  {'Binary':<25s} {'Acc':>8s} {'Correct':>8s} {'Total':>8s}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    for label, info in results["binary_accuracy"].items():
        print(f"  {label:<25s} {info['accuracy']:>8.4f} {info['correct']:>8d} {info['total']:>8d}")

    print(f"\n  {'Magnification':<25s} {'Acc':>8s} {'Correct':>8s} {'Total':>8s}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    for mag, info in results["magnification_accuracy"].items():
        print(f"  {mag:<25s} {info['accuracy']:>8.4f} {info['correct']:>8d} {info['total']:>8d}")
    print(f"{'='*60}\n")


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    if args.skip_existing and (output_dir / "eval_results.json").exists():
        print(f"[skip] eval_results.json already exists: {output_dir / 'eval_results.json'}")
        return

    if vllm is None:
        raise ImportError(f"vllm is required for evaluation: {VLLM_IMPORT_ERROR}")

    # Load task config and dataset
    task_config = load_task_config(args.task_config)
    allowed_labels = get_allowed_labels(task_config)

    # Load the pre-split dataset (DatasetDict). Use the specified split.
    print(f"[load] dataset: {args.dataset_path}  split={args.data_split}")
    eval_dataset = load_dataset_split(args.dataset_path, dataset_name=None, split=args.data_split)
    print(f"[load] evaluating {len(eval_dataset)} samples from split '{args.data_split}'")

    if args.max_samples is not None:
        eval_dataset = eval_dataset.select(range(min(args.max_samples, len(eval_dataset))))
    print(f"[eval] evaluating {len(eval_dataset)} samples")

    # Count unique patients in the eval split
    eval_patient_ids = set()
    for sample in eval_dataset:
        eval_patient_ids.add(str(sample.get("patient_or_core_id", "")))
    print(f"[split] unique patients: {len(eval_patient_ids)}")

    # Load model
    model_name_or_path = resolve_model_name_or_path(args.model_path)
    processor, tokenizer, resolved_model_path, _, _ = load_qwen_vl_runtime(
        model_name_or_path,
        image_max_pixels=args.image_max_pixels,
        image_min_pixels=args.image_min_pixels,
    )
    print(f"[model] {resolved_model_path}")

    # Initialize vLLM
    llm = vllm.LLM(
        model=resolved_model_path,
        trust_remote_code=True,
        tensor_parallel_size=max(args.tensor_parallel_size, 1),
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="bfloat16",
        limit_mm_per_prompt=json.loads(args.limit_mm_per_prompt),
        enable_prefix_caching=True,
        enforce_eager=args.enforce_eager,
        max_model_len=None,
    )

    sampling_params = vllm.SamplingParams(
        temperature=args.temperature,
        top_p=1.0,
        max_tokens=args.max_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
        skip_special_tokens=False,
    )

    # Build vLLM inputs
    print("[prepare] building multimodal prompts...")
    all_vllm_inputs = []
    for sample in eval_dataset:
        messages = build_prompt_messages(
            sample, task_config=task_config,
            prompt_style=args.prompt_style, use_hint=args.use_hint,
        )
        image_paths = resolve_images(sample)
        pil_images = open_images(image_paths)
        processor_messages = to_processor_messages(messages, len(pil_images))
        apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template
        raw_prompt = apply_chat_template(
            processor_messages, add_generation_prompt=True, tokenize=False,
        )
        mm_images = pil_images[0] if len(pil_images) == 1 else pil_images
        all_vllm_inputs.append({
            "prompt": raw_prompt,
            "multi_modal_data": {"image": mm_images},
        })

    n_total = len(all_vllm_inputs)
    batch_size = args.batch_size if args.batch_size > 0 else n_total

    # Generate in batches with real-time progress
    print(f"[generate] running inference on {n_total} samples (batch_size={batch_size})...")
    t_start = time.time()
    all_outputs: list = []
    n_batches = (n_total + batch_size - 1) // batch_size

    progress_iter = range(n_batches)
    if tqdm is not None:
        pbar = tqdm(total=n_total, desc="generate", unit="sample",
                     bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] acc={postfix}")
    else:
        pbar = None

    running_correct = 0
    running_done = 0

    for batch_idx in progress_iter:
        start = batch_idx * batch_size
        end = min(start + batch_size, n_total)
        batch_inputs = all_vllm_inputs[start:end]
        batch_samples = eval_dataset.select(range(start, end))

        batch_outputs = llm.generate(batch_inputs, sampling_params=sampling_params, use_tqdm=False)

        # Parse batch predictions immediately for real-time accuracy
        for sample, output in zip(batch_samples, batch_outputs):
            raw_text = output.outputs[0].text
            thought_text = extract_thought_prefix_until_end_think(
                raw_text, keep_end_tag=KEEP_END_THINK_TAG,
            )
            # Parse from content after </think  > if present; else full text.
            _end_tag = "</think" + ">"
            if _end_tag in raw_text:
                after_think = raw_text.split(_end_tag, 1)[-1].strip()
                parse_candidate = after_think if after_think else raw_text
            else:
                parse_candidate = raw_text

            predicted_label = parse_target_label(parse_candidate, task_config)
            true_label = get_target_label(sample, task_config)
            correct = predicted_label == true_label

            if correct:
                running_correct += 1
            running_done += 1

            all_outputs.append({
                "sample": sample,
                "output": output,
                "raw_text": raw_text,
                "thought_text": thought_text,
                "predicted_label": predicted_label,
                "true_label": true_label,
                "correct": correct,
            })

        # Update progress bar postfix with live accuracy
        if pbar is not None:
            live_acc = running_correct / running_done if running_done > 0 else 0.0
            pbar.set_postfix_str(f"{live_acc:.4f}")
            pbar.update(end - start)
        else:
            elapsed = time.time() - t_start
            rate = running_done / elapsed if elapsed > 0 else 0
            live_acc = running_correct / running_done if running_done > 0 else 0.0
            print(f"  [batch {batch_idx+1}/{n_batches}] {running_done}/{n_total} "
                  f"({running_done/n_total:.1%}) | acc={live_acc:.4f} | "
                  f"{rate:.1f} samples/s | elapsed={elapsed:.0f}s")

    if pbar is not None:
        pbar.close()

    elapsed_total = time.time() - t_start
    print(f"[generate] done: {n_total} samples in {elapsed_total:.1f}s "
          f"({n_total/elapsed_total:.1f} samples/s)")

    # Build final predictions list from collected outputs
    predictions: list[dict[str, Any]] = []
    for item in all_outputs:
        sample = item["sample"]
        predictions.append({
            "sample_id": sample.get("sample_id", ""),
            "prompt_idx": sample.get("prompt_idx", -1),
            "patient_or_core_id": sample.get("patient_or_core_id", ""),
            "true_label": item["true_label"],
            "predicted_label": item["predicted_label"],
            "correct": item["correct"],
            "binary_label": str(sample.get("binary_label", "")),
            "magnification": str(sample.get("magnification", "")),
            "response_text": item["raw_text"],
            "thought_text": item["thought_text"],
        })

    # Compute metrics
    results = compute_metrics(predictions, allowed_labels)
    results["model_path"] = resolved_model_path
    results["dataset_path"] = str(args.dataset_path)
    results["data_split"] = args.data_split
    results["prompt_style"] = args.prompt_style
    results["temperature"] = args.temperature
    results["max_tokens"] = args.max_tokens
    results["n_test_samples"] = len(predictions)
    results["n_test_patients"] = len(eval_patient_ids)

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save per-sample predictions as parquet
    pred_dataset = datasets.Dataset.from_list(predictions)
    pred_dataset.to_parquet(str(output_dir / "predictions.parquet"))

    # Save aggregated results as JSON
    with (output_dir / "eval_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print_summary_table(results, resolved_model_path)
    print(f"[saved] predictions: {output_dir / 'predictions.parquet'}")
    print(f"[saved] results:     {output_dir / 'eval_results.json'}")


if __name__ == "__main__":
    main()
