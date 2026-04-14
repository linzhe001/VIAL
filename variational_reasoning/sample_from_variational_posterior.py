import argparse
import sys
from pathlib import Path

import datasets
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import vllm
except ImportError as exc:
    vllm = None
    VLLM_IMPORT_ERROR = exc
else:
    VLLM_IMPORT_ERROR = None


REPO_ROOT = Path(__file__).resolve().parents[1]
# original default: zhouxiangxin/Variational-Posterior-PB-4B
# changed default: local LLaMA-Factory output for Qwen3-0.6B
DEFAULT_POSTERIOR_NAME = str(REPO_ROOT / "LLaMA-Factory" / "output" / "Variational-Posterior-0.6B")
# original default dataset source: zhouxiangxin/Bespoke-Stratos-17k-Train-Posterior-PB
# changed default dataset source: local downloaded dataset directory
DEFAULT_PB_DATASET_PATH = str(REPO_ROOT / "datasets" / "Bespoke-Stratos-17k-Train-Posterior-PB")
DEFAULT_PA_DATASET_NAME = "zhouxiangxin/Bespoke-Stratos-17k-Train-Posterior-PA"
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


def get_vllm_unavailable_reason() -> str:
    if VLLM_IMPORT_ERROR is None:
        return "vllm is not available in the current environment."
    return f"vllm is not available in the current environment: {VLLM_IMPORT_ERROR}"


def resolve_generation_backend(requested_backend: str) -> str:
    if requested_backend == "auto":
        if torch.cuda.is_available() and vllm is not None:
            return "vllm"

        if not torch.cuda.is_available():
            print("[info] CUDA is not available, falling back to transformers backend.", file=sys.stderr)
        elif vllm is None:
            print(f"[warn] {get_vllm_unavailable_reason()} Falling back to transformers backend.", file=sys.stderr)
        return "transformers"

    return requested_backend


def generate_with_vllm(prompts, args, tensor_parallel_size: int):
    if vllm is None:
        raise ImportError(f"{get_vllm_unavailable_reason()} Use --backend transformers instead.")

    vllm_args = {
        "model": resolve_model_name_or_path(args.posterior_name),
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
        seed=args.seed,
    )
    outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=True)
    return [output.outputs[0].text for output in outputs]


def generate_with_transformers(prompts, args):
    model_name_or_path = resolve_model_name_or_path(args.posterior_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    responses = []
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
        responses.extend(tokenizer.batch_decode(generated_tokens, skip_special_tokens=False))

    return responses


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, help="Random seed, also used as the split ID of generated data.")
    parser.add_argument(
        "--prompt_template",
        type=str,
        choices=["A", "B"],
        default="B",
        help="Specify the prompt template used by variational posterior, A or B.",
    )
    parser.add_argument("--posterior_name", type=str, default=DEFAULT_POSTERIOR_NAME, help="Model path of trained variational posterior.")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "transformers", "vllm"],
        # original behavior: vllm-only generation
        # changed default: auto, which prefers vllm on CUDA and falls back to transformers locally
        default="auto",
        help="Generation backend.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=DEFAULT_PB_DATASET_PATH,
        help="Local dataset directory. Used by default for template B.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Optional Hugging Face dataset name. Used when dataset_path is empty or for template A.",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=0,
        help="Tensor parallel size. Use 0 to auto-detect from visible GPUs.",
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90, help="vLLM GPU memory utilization.")
    parser.add_argument("--max_tokens", type=int, default=4096, help="Maximum number of tokens to generate.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for a smoke test.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for the transformers backend.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Local output directory. Defaults to artifacts/variational_reasoning/<posterior_name>-<seed>.",
    )
    parser.add_argument("--push_to_hub_repo", type=str, default=None, help="Optional Hugging Face dataset repo to upload to.")
    parser.add_argument("--private", action="store_true", help="Upload to a private Hugging Face dataset repo.")
    return parser.parse_args()


def main():
    args = parse_args()

    dataset_path = args.dataset_path if args.prompt_template == "B" else None
    dataset_name = args.dataset_name
    if args.prompt_template == "A" and not dataset_name:
        dataset_name = DEFAULT_PA_DATASET_NAME

    dataset = load_dataset_split(dataset_path, dataset_name)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    assert len(dataset) > 0

    posterior_name = args.posterior_name
    tensor_parallel_size = resolve_tensor_parallel_size(args.tensor_parallel_size)

    prompts = []
    for data in tqdm(dataset, desc="prepare prompts"):
        prompts.append(data["prompt"])

    selected_backend = resolve_generation_backend(args.backend)
    print(f"generation backend: {selected_backend}")
    worst_case_new_tokens = len(prompts) * args.max_tokens
    print(
        "sampling config: "
        f"seed={args.seed} prompts={len(prompts)} batch_size={args.batch_size} "
        f"max_tokens={args.max_tokens} worst_case_new_tokens={worst_case_new_tokens}"
    )
    if selected_backend == "transformers" and args.max_tokens >= 8192 and len(prompts) >= 1024:
        print(
            "[warn] transformers backend is using a very large max_tokens setting on a large prompt set. "
            "This can be very slow.",
            file=sys.stderr,
        )

    if selected_backend == "vllm":
        try:
            model_responses = generate_with_vllm(prompts, args, tensor_parallel_size)
        except Exception as exc:
            if args.backend != "auto":
                raise
            print(
                f"[warn] vllm backend failed with {exc.__class__.__name__}: {exc}. Falling back to transformers backend.",
                file=sys.stderr,
            )
            model_responses = generate_with_transformers(prompts, args)
    else:
        model_responses = generate_with_transformers(prompts, args)

    # original output column here: variational_posterior_responses
    # changed output column here: posterior_responses, which matches downstream scripts
    dataset = dataset.add_column("posterior_responses", model_responses)
    if "prompt_idx" not in dataset.column_names:
        dataset = dataset.add_column("prompt_idx", list(range(len(dataset))))

    datadict = datasets.DatasetDict({"train": dataset})
    posterior_stem = Path(posterior_name).name
    output_dir = args.output_dir or str(DEFAULT_OUTPUT_ROOT / f"{posterior_stem}-{args.seed}")
    datadict.save_to_disk(output_dir)
    print(f"saved to local dataset: {output_dir}")

    if args.push_to_hub_repo:
        print(f"push to hub: {args.push_to_hub_repo}")
        datadict.push_to_hub(args.push_to_hub_repo, private=args.private)


if __name__ == "__main__":
    main()
