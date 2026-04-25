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
    extract_thought_prefix_until_end_think,
    load_dataset_split,
    load_qwen_vl_runtime,
    load_task_config,
    open_images,
    resolve_images,
    resolve_model_name_or_path,
    to_processor_messages,
)

KEEP_END_THINK_TAG = True  # breakhis pipeline does not use <|end_of_thought|>


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--posterior_name", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--backend", type=str, choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--limit_mm_per_prompt", type=str, default='{"image": 1}')
    parser.add_argument("--image_max_pixels", type=int, default=DEFAULT_IMAGE_MAX_PIXELS)
    parser.add_argument("--image_min_pixels", type=int, default=DEFAULT_IMAGE_MIN_PIXELS)
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH))
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--push_to_hub_repo", type=str, default=None)
    parser.add_argument("--private", action="store_true")
    return parser.parse_args()


def generate_with_transformers(dataset, args, posterior_name, processor, tokenizer, template, task_config):
    from transformers import AutoModelForImageTextToText, AutoModelForVision2Seq

    model_kwargs = {"trust_remote_code": True, "torch_dtype": torch.bfloat16}
    try:
        model = AutoModelForImageTextToText.from_pretrained(posterior_name, **model_kwargs).eval()
    except Exception:
        model = AutoModelForVision2Seq.from_pretrained(posterior_name, **model_kwargs).eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    responses = []
    for sample in tqdm(dataset, desc="generate multimodal responses"):
        messages = build_prompt_messages(sample, task_config=task_config, prompt_style="posterior", use_hint=True)
        image_paths = resolve_images(sample)
        pil_images = open_images(image_paths)
        processor_messages = to_processor_messages(messages, len(pil_images))
        apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template
        raw_prompt = apply_chat_template(processor_messages, add_generation_prompt=True, tokenize=False)
        prompt_inputs = processor(text=[raw_prompt], images=pil_images, return_tensors="pt")
        prompt_len = int(prompt_inputs["input_ids"].shape[1])
        prompt_inputs = {k: v.to(device) for k, v in prompt_inputs.items()}
        with torch.no_grad():
            outputs = model.generate(
                **prompt_inputs,
                do_sample=True,
                temperature=0.7,
                top_p=1.0,
                top_k=0,
                max_new_tokens=args.max_tokens,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = outputs[0][prompt_len:]
        responses.append(tokenizer.decode(generated, skip_special_tokens=False))
    return responses


def main():
    args = parse_args()
    if args.backend == "vllm" and vllm is None:
        raise ImportError(f"vllm is required for multimodal posterior sampling: {VLLM_IMPORT_ERROR}")

    dataset = load_dataset_split(args.dataset_path, args.dataset_name)
    task_config = load_task_config(args.task_config)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    if len(dataset) == 0:
        raise ValueError("Empty dataset.")

    posterior_name = resolve_model_name_or_path(args.posterior_name)
    processor, tokenizer, posterior_name, image_max_pixels, image_min_pixels = load_qwen_vl_runtime(
        posterior_name,
        image_max_pixels=args.image_max_pixels,
        image_min_pixels=args.image_min_pixels,
    )

    if args.backend == "vllm":
        llm = vllm.LLM(
            model=posterior_name,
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
            temperature=0.7,
            top_p=1.0,
            top_k=-1,
            max_tokens=args.max_tokens,
            seed=args.seed,
            stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
            skip_special_tokens=False,
        )

        vllm_inputs = []
        for sample in tqdm(dataset, desc="prepare multimodal prompts"):
            messages = build_prompt_messages(sample, task_config=task_config, prompt_style="posterior", use_hint=True)
            image_paths = resolve_images(sample)
            pil_images = open_images(image_paths)
            processor_messages = to_processor_messages(messages, len(pil_images))
            apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template
            raw_prompt = apply_chat_template(processor_messages, add_generation_prompt=True, tokenize=False)
            mm_images = pil_images[0] if len(pil_images) == 1 else pil_images
            vllm_inputs.append(
                {
                    "prompt": raw_prompt,
                    "multi_modal_data": {"image": mm_images},
                }
            )

        outputs = llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=True)
        responses = [extract_thought_prefix_until_end_think(output.outputs[0].text, keep_end_tag=KEEP_END_THINK_TAG) for output in outputs]
    else:
        responses = generate_with_transformers(dataset, args, posterior_name, processor, tokenizer, None, task_config)

    responses = [extract_thought_prefix_until_end_think(text, keep_end_tag=KEEP_END_THINK_TAG) for text in responses]

    columns = {name: dataset[name] for name in dataset.column_names}
    columns["posterior_responses"] = responses
    if "prompt_idx" not in columns:
        columns["prompt_idx"] = list(range(len(dataset)))
    result = datasets.Dataset.from_dict(columns)
    datadict = datasets.DatasetDict({"train": result})

    output_dir = Path(args.output_dir or DEFAULT_ARTIFACT_ROOT / f"{Path(posterior_name).name}-{args.seed}")
    datadict.save_to_disk(str(output_dir))
    print(f"saved to local dataset: {output_dir}")

    if args.push_to_hub_repo:
        datadict.push_to_hub(args.push_to_hub_repo, private=args.private)
        print(f"push to hub: {args.push_to_hub_repo}")


if __name__ == "__main__":
    main()
