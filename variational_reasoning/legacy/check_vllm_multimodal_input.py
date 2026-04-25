#!/usr/bin/env python
"""Sanity-check vLLM multimodal inputs with Qwen3-VL.

Goal
- Reproduce the same vLLM multimodal calling convention used by
  `variational_reasoning/sample_from_variational_posterior.py`.
- Replace the chat/messages with the style used in `tools/temp.py`:
  a single user message with one image + one text.

Typical usage (smoke dataset):
  /autodl-fs/data/envs/verl/bin/python variational_reasoning/check_vllm_multimodal_input.py \
    --dataset_path /autodl-fs/data/datasets/breakhis_variational_posterior_smoke_1 \
    --model /root/VIAL/models/Qwen3-VL-2B-Thinking \
    --image_path /root/VIAL/output/mm_check/temp_example.jpg \
    --max_samples 1 --max_tokens 256

If you don't have a local image yet, use --image_url to download one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import sys

from PIL import Image

try:
    import vllm
except ImportError as exc:  # pragma: no cover
    vllm = None
    VLLM_IMPORT_ERROR = exc
else:
    VLLM_IMPORT_ERROR = None

# Allow running from arbitrary working dirs / envs without PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from variational_reasoning.breakhis_vlm import (
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_IMAGE_MIN_PIXELS,
    DEFAULT_MODEL_PATH,
    load_dataset_split,
    load_qwen_vl_runtime,
    resolve_model_name_or_path,
)


DEFAULT_IMAGE_URL = (
    "https://th.bing.com/th/id/R.d2022dbefff1798158359ff638f6fee0"
    "?rik=a%2fQ%2fwkec4zYA8g"
    "&riu=http%3a%2f%2fi0.hdslb.com%2fbfs%2farchive%2f6855d9829070fbb0c6d49e83691bca58a82afe65.jpg"
    "&ehk=0E250CdODBBzqo8exi3nd1bwIYexbX1samO6oueVLtw%3d&risl=&pid=ImgRaw&r=0"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")

    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--image_url", type=str, default=None)
    parser.add_argument("--download_dir", type=str, default=str(Path("output") / "mm_check"))

    parser.add_argument("--text", type=str, default="describe this image")
    parser.add_argument("--max_samples", type=int, default=1)

    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--limit_mm_per_prompt", type=str, default='{"image": 1}')
    parser.add_argument("--image_max_pixels", type=int, default=DEFAULT_IMAGE_MAX_PIXELS)
    parser.add_argument("--image_min_pixels", type=int, default=DEFAULT_IMAGE_MIN_PIXELS)
    parser.add_argument("--enforce_eager", action="store_true")
    return parser.parse_args()


def _download(url: str, download_dir: Path) -> Path:
    import urllib.request

    download_dir.mkdir(parents=True, exist_ok=True)
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    out_path = download_dir / f"download_{url_hash}.jpg"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    urllib.request.urlretrieve(url, str(out_path))
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to download image: {url}")
    return out_path


def _load_image(image_path: str) -> Image.Image:
    with Image.open(image_path) as image:
        return image.convert("RGB")


def _build_temp_style_processor_messages(text: str) -> list[dict[str, Any]]:
    # Match `tools/temp.py`: single user message with one image and one text.
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": text},
            ],
        }
    ]


def main() -> None:
    args = parse_args()

    if vllm is None:
        raise ImportError(f"vllm is required: {VLLM_IMPORT_ERROR}")

    if args.dataset_path is None and args.dataset_name is None:
        raise ValueError("Provide --dataset_path or --dataset_name so we can enumerate smoke samples.")

    dataset = load_dataset_split(args.dataset_path, args.dataset_name, split=args.split)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(int(args.max_samples), len(dataset))))
    if len(dataset) == 0:
        raise ValueError("Empty dataset.")

    model_path = resolve_model_name_or_path(args.model)
    processor, tokenizer, model_path, _, _ = load_qwen_vl_runtime(
        model_path,
        image_max_pixels=args.image_max_pixels,
        image_min_pixels=args.image_min_pixels,
    )

    image_path = args.image_path
    if not image_path:
        image_url = args.image_url or os.environ.get("VLLM_MM_IMAGE_URL") or DEFAULT_IMAGE_URL
        image_path = str(_download(image_url, Path(args.download_dir)))

    pil_image = _load_image(image_path)
    processor_messages = _build_temp_style_processor_messages(args.text)

    apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template
    raw_prompt = apply_chat_template(processor_messages, add_generation_prompt=True, tokenize=False)

    llm = vllm.LLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=max(int(args.tensor_parallel_size), 1),
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        dtype="bfloat16",
        limit_mm_per_prompt=json.loads(args.limit_mm_per_prompt),
        enable_prefix_caching=True,
        enforce_eager=bool(args.enforce_eager),
        max_model_len=None,
    )

    sampling_params = vllm.SamplingParams(
        temperature=0.7,
        top_p=1.0,
        top_k=-1,
        max_tokens=int(args.max_tokens),
        seed=int(args.seed),
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
        skip_special_tokens=False,
    )

    vllm_inputs = []
    for _ in range(len(dataset)):
        vllm_inputs.append(
            {
                "prompt": raw_prompt,
                "multi_modal_data": {"image": pil_image},
            }
        )

    print("=== vLLM multimodal check ===")
    print("model=", model_path)
    print("dataset_len=", len(dataset))
    print("image_path=", image_path)
    print("image_size=", getattr(pil_image, "size", None))
    print("prompt_preview=", raw_prompt[:300].replace("\n", "\\n"))
    print("=============================")

    outputs = llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=True)
    for idx, output in enumerate(outputs):
        text = output.outputs[0].text if output.outputs else ""
        print(f"\n--- output[{idx}] ---")
        print(text)


if __name__ == "__main__":
    main()
