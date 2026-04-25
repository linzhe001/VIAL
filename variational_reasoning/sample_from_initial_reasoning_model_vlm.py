"""Sample M thinking traces from the initial (base) reasoning model for each example.

Algorithm 1 Steps 4-5:
  - Step 4: For each training example, sample M complete thinking traces from
    the initial model pi_{theta_0}.  We use prompt_style="final" (no label hint)
    so the model reasons freely.
  - Step 5: Compute per-sample accuracy weights.  For each trace we parse the
    predicted label and compute w_m = 1(predicted == true_label).  Traces whose
    predicted label does not match the true label receive weight 0.

Output: a DatasetDict saved to disk.  Each row corresponds to one
(sample, trace) pair and contains the original columns plus:
  - trace_index   – int, which of the M traces (0 … M-1)
  - trace_text    – full generated text (thinking + answer)
  - predicted_label – parsed label from the trace, or None
  - accuracy_weight – 1.0 if predicted_label == true_label else 0.0
"""

import argparse
import json
from pathlib import Path

import datasets
import torch
from tqdm.auto import tqdm

try:
    import vllm
except ImportError as exc:
    vllm = None
    VLLM_IMPORT_ERROR = exc
else:
    VLLM_IMPORT_ERROR = None

from variational_reasoning.breakhis_vlm import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_IMAGE_MIN_PIXELS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TASK_CONFIG_PATH,
    build_prompt_messages,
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample M thinking traces from the initial base model and compute accuracy weights."
    )
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=8,
                        help="Number M of thinking traces to sample per example.")
    parser.add_argument("--backend", type=str, choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit the number of dataset examples (not traces).")
    parser.add_argument("--limit_mm_per_prompt", type=str, default='{"image": 1}')
    parser.add_argument("--image_max_pixels", type=int, default=DEFAULT_IMAGE_MAX_PIXELS)
    parser.add_argument("--image_min_pixels", type=int, default=DEFAULT_IMAGE_MIN_PIXELS)
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.backend == "vllm" and vllm is None:
        raise ImportError(f"vllm is required: {VLLM_IMPORT_ERROR}")

    dataset = load_dataset_split(args.dataset_path, args.dataset_name)
    task_config = load_task_config(args.task_config)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    if len(dataset) == 0:
        raise ValueError("Empty dataset.")

    model_name = resolve_model_name_or_path(args.model_name_or_path)
    processor, tokenizer, model_name, _, _ = load_qwen_vl_runtime(
        model_name,
        image_max_pixels=args.image_max_pixels,
        image_min_pixels=args.image_min_pixels,
    )

    # Build vLLM inputs – each example is replicated M times.
    if args.backend == "vllm":
        llm = vllm.LLM(
            model=model_name,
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
            top_k=-1,
            max_tokens=args.max_tokens,
            seed=args.seed,
            stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
            skip_special_tokens=False,
        )

        # Prepare expanded inputs: M copies per example.
        vllm_inputs = []
        example_indices = []  # maps expanded index → original example index
        for sample_idx, sample in enumerate(tqdm(dataset, desc="prepare prompts")):
            messages = build_prompt_messages(
                sample, task_config=task_config, prompt_style="final", use_hint=False,
            )
            image_paths = resolve_images(sample)
            pil_images = open_images(image_paths)
            processor_messages = to_processor_messages(messages, len(pil_images))
            apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template
            raw_prompt = apply_chat_template(processor_messages, add_generation_prompt=True, tokenize=False)
            mm_images = pil_images[0] if len(pil_images) == 1 else pil_images

            for _m in range(args.num_samples):
                vllm_inputs.append({
                    "prompt": raw_prompt,
                    "multi_modal_data": {"image": mm_images},
                })
                example_indices.append(sample_idx)

        outputs = llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=True)
        raw_texts = [output.outputs[0].text for output in outputs]
    else:
        raise NotImplementedError("transformers backend is not implemented for initial sampling; use vllm.")

    # Collect traces per example and compute accuracy weights.
    result_rows: list[dict] = []
    true_labels = [get_target_label(dataset[i], task_config) for i in range(len(dataset))]

    for exp_idx, raw_text in enumerate(raw_texts):
        sample_idx = example_indices[exp_idx]
        trace_index = exp_idx - sample_idx * args.num_samples  # 0..M-1

        predicted_label = parse_target_label(raw_text, task_config)
        true_label = true_labels[sample_idx]
        accuracy_weight = 1.0 if predicted_label == true_label else 0.0

        row = {
            "trace_index": trace_index,
            "trace_text": raw_text,
            "predicted_label": predicted_label or "",
            "accuracy_weight": accuracy_weight,
        }
        # Include all original columns.
        for col in dataset.column_names:
            row[col] = dataset[sample_idx][col]
        result_rows.append(row)

    result_dataset = datasets.Dataset.from_list(result_rows)
    datadict = datasets.DatasetDict({"train": result_dataset})

    output_dir = Path(args.output_dir or DEFAULT_ARTIFACT_ROOT / f"initial_samples-{Path(model_name).name}")
    datadict.save_to_disk(str(output_dir))
    print(f"saved {len(result_dataset)} traces ({len(dataset)} examples × {args.num_samples}) to: {output_dir}")

    # Print accuracy summary.
    correct = sum(1 for r in result_rows if r["accuracy_weight"] > 0)
    print(f"accuracy: {correct}/{len(result_rows)} = {correct / len(result_rows):.4f}")


if __name__ == "__main__":
    main()
