import argparse
from pathlib import Path

import datasets
import torch
from jinja2 import Template
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import vllm
except ImportError:
    vllm = None


REPO_ROOT = Path(__file__).resolve().parents[1]
# original default: zhouxiangxin/Variational-Posterior-PB-4B
# changed default: local LLaMA-Factory output for Qwen3-0.6B
DEFAULT_POSTERIOR_NAME = str(REPO_ROOT / "LLaMA-Factory" / "output" / "Variational-Posterior-0.6B")
# original default: zhouxiangxin/Initial-Reasoning-4B
# changed default: local LLaMA-Factory output for Qwen3-0.6B
DEFAULT_INITIAL_REASONING_MODEL = str(REPO_ROOT / "LLaMA-Factory" / "output" / "Initial-Reasoning-0.6B")
# original dataset source: zhouxiangxin/Bespoke-Stratos-17k-Reformatted
# changed default dataset source: local downloaded dataset directory
DEFAULT_BESPOKE_DATASET_PATH = str(REPO_ROOT / "datasets" / "Bespoke-Stratos-17k-Reformatted")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "variational_reasoning"


def load_dataset_split(local_path: str | None, dataset_name: str | None, split: str = "train"):
    if local_path:
        dataset_path = Path(local_path).expanduser().resolve()
        if (dataset_path / "dataset_dict.json").exists() or (dataset_path / "state.json").exists():
            loaded = datasets.load_from_disk(str(dataset_path))
            return loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded

        data_dir = dataset_path / "data" if (dataset_path / "data").exists() else dataset_path
        return datasets.load_dataset("parquet", data_dir=str(data_dir), split=split)

    if not dataset_name:
        raise ValueError("Either local_path or dataset_name must be provided.")

    return datasets.load_dataset(dataset_name, split=split)


def resolve_tensor_parallel_size(requested_size: int) -> int:
    if requested_size and requested_size > 0:
        return requested_size

    if torch.cuda.is_available():
        return max(torch.cuda.device_count(), 1)

    return 1


def resolve_model_name_or_path(model_name_or_path: str) -> str:
    candidate_path = Path(model_name_or_path).expanduser()
    if candidate_path.exists():
        return str(candidate_path.resolve())
    if model_name_or_path.startswith("/") or model_name_or_path.startswith("."):
        raise FileNotFoundError(f"Local model path does not exist: {candidate_path}")
    return model_name_or_path


def generate_with_vllm(prompts, args, tensor_parallel_size: int):
    if vllm is None:
        raise ImportError("vllm is not available in the current environment. Use --backend transformers instead.")

    vllm_args = {
        "model": resolve_model_name_or_path(args.initial_reasoning_model),
        "trust_remote_code": True,
        # original: tensor_parallel_size=4
        # changed to: auto-detect visible GPUs unless overridden by CLI
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": "bfloat16",
        "enable_prefix_caching": True,
        "enable_sleep_mode": False,
        "max_model_len": None,
    }
    llm = vllm.LLM(**vllm_args)
    sampling_params = vllm.SamplingParams(
        temperature=0.7,
        top_p=1.0,
        top_k=-1,
        max_tokens=args.max_tokens,
        include_stop_str_in_output=True,
        seed=args.split_idx,
        stop=["<|end_of_solution|>"],
    )
    outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=True)
    return [output.outputs[0].text for output in outputs]


def truncate_at_stop(text: str, stop_text: str) -> str:
    stop_index = text.find(stop_text)
    if stop_index == -1:
        return text
    return text[: stop_index + len(stop_text)]


def generate_with_transformers(prompts, args):
    model_name_or_path = resolve_model_name_or_path(args.initial_reasoning_model)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    responses = []
    stop_text = "<|end_of_solution|>"
    for start in tqdm(range(0, len(prompts), args.batch_size), desc="generate responses"):
        batch_prompts = prompts[start : start + args.batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.7,
                top_p=1.0,
                max_new_tokens=args.max_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_token_count = inputs["input_ids"].shape[1]
        generated_tokens = outputs[:, prompt_token_count:]
        batch_responses = tokenizer.batch_decode(generated_tokens, skip_special_tokens=False)
        responses.extend(truncate_at_stop(response, stop_text) for response in batch_responses)

    return responses


def apply_bespoke_stratos_reasoning_prompt_template(question: str):
    prompt = Template(
        "<|im_start|>system\nYour role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <|begin_of_thought|> {thought with steps separated with '\\n\\n'} <|end_of_thought|> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: <|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|> Now, try to solve the following question through the above guidelines:<|im_end|>\n<|im_start|>user\n{{question}}<|im_end|>\n<|im_start|>assistant\n<|begin_of_thought|>\n\n",
        keep_trailing_newline=True,
    ).render(question=question)
    return prompt


def parse_args():
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("--posterior_name", type=str, default=DEFAULT_POSTERIOR_NAME, help="Model path of trained variational posterior.")
    args_parser.add_argument("--initial_reasoning_model", type=str, default=DEFAULT_INITIAL_REASONING_MODEL, help="Model path of initial reasoning model.")
    args_parser.add_argument(
        "--backend",
        type=str,
        choices=["transformers", "vllm"],
        # original behavior: vllm-only generation
        # changed default: transformers, so local single-GPU 0.6B runs even if vllm is unavailable
        default="transformers",
        help="Generation backend.",
    )
    args_parser.add_argument("--split_idx", type=int, required=True, help="Index of the split to process.")
    args_parser.add_argument(
        "--posterior_dataset_path",
        type=str,
        default=None,
        help="Local dataset directory produced by sample_from_variational_posterior.py. Defaults to artifacts/variational_reasoning/<posterior_name>-<split_idx>.",
    )
    args_parser.add_argument(
        "--bespoke_dataset_path",
        type=str,
        default=DEFAULT_BESPOKE_DATASET_PATH,
        help="Local Bespoke-Stratos-17k-Reformatted dataset directory.",
    )
    args_parser.add_argument(
        "--posterior_dataset_name",
        type=str,
        default=None,
        help="Optional Hugging Face dataset name for posterior samples.",
    )
    args_parser.add_argument(
        "--bespoke_dataset_name",
        type=str,
        default=None,
        help="Optional Hugging Face dataset name for Bespoke-Stratos-17k-Reformatted.",
    )
    args_parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=0,
        help="Tensor parallel size. Use 0 to auto-detect from visible GPUs.",
    )
    args_parser.add_argument("--gpu_memory_utilization", type=float, default=0.90, help="vLLM GPU memory utilization.")
    args_parser.add_argument("--sampling_n", type=int, default=8, help="Number of continuations sampled for each prompt.")
    args_parser.add_argument("--max_tokens", type=int, default=4096, help="Maximum number of tokens to generate.")
    args_parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for a smoke test.")
    args_parser.add_argument("--batch_size", type=int, default=4, help="Batch size for the transformers backend.")
    args_parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Local output directory. Defaults to artifacts/variational_reasoning/<posterior_name>-<split_idx>-initial_response.",
    )
    args_parser.add_argument("--push_to_hub_repo", type=str, default=None, help="Optional Hugging Face dataset repo to upload to.")
    args_parser.add_argument("--private", action="store_true", help="Upload to a private Hugging Face dataset repo.")
    return args_parser.parse_args()


def main():
    args = parse_args()
    print(f"split_idx={args.split_idx}")

    clean_posterior_name = Path(args.posterior_name).name
    dataset_name = f"{clean_posterior_name}-{args.split_idx}"
    posterior_dataset_path = args.posterior_dataset_path or str(DEFAULT_OUTPUT_ROOT / dataset_name)

    posterior_dataset = load_dataset_split(posterior_dataset_path, args.posterior_dataset_name)
    bespoke_dataset = load_dataset_split(args.bespoke_dataset_path, args.bespoke_dataset_name)

    if args.max_samples is not None:
        limited_size = min(args.max_samples, len(bespoke_dataset), len(posterior_dataset))
        posterior_dataset = posterior_dataset.select(range(limited_size))
        bespoke_dataset = bespoke_dataset.select(range(limited_size))

    assert len(posterior_dataset) == len(bespoke_dataset)

    tensor_parallel_size = resolve_tensor_parallel_size(args.tensor_parallel_size)

    prompt_idx_list = []
    prompts = []
    correct_format_list = []
    for sample_idx in tqdm(range(len(bespoke_dataset)), desc="prepare prompts"):
        prompt = apply_bespoke_stratos_reasoning_prompt_template(bespoke_dataset[sample_idx]["question_content"])

        posterior_response = posterior_dataset[sample_idx]["posterior_responses"]
        think_index = posterior_response.find("<|end_of")
        if think_index != -1:
            think_content = posterior_response[:think_index] + "<|end_of"
            correct_format_value = 1
        else:
            think_content = posterior_response + "<|end_of"
            correct_format_value = 0

        for _ in range(args.sampling_n):
            prompts.append(prompt + think_content)
            prompt_idx_list.append(posterior_dataset[sample_idx]["prompt_idx"])
            correct_format_list.append(correct_format_value)

    if args.backend == "vllm":
        model_responses = generate_with_vllm(prompts, args, tensor_parallel_size)
    else:
        model_responses = generate_with_transformers(prompts, args)

    res_dict = {
        "prompt_idx": prompt_idx_list,
        "prompts": prompts,
        "correct_format": correct_format_list,
        "initial_responses": model_responses,
    }

    dataset = datasets.Dataset.from_dict(res_dict)
    datadict = datasets.DatasetDict({"train": dataset})
    output_dir = args.output_dir or str(DEFAULT_OUTPUT_ROOT / f"{dataset_name}-initial_response")
    datadict.save_to_disk(output_dir)
    print(f"saved to local dataset: {output_dir}")

    if args.push_to_hub_repo:
        print(f"push to hub: {args.push_to_hub_repo}")
        datadict.push_to_hub(args.push_to_hub_repo, private=args.private)


if __name__ == "__main__":
    main()
