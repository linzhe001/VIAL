from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import datasets
import yaml
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_MODEL_PATH = str(REPO_ROOT / "models" / "Qwen3-VL-2B-Thinking")
DEFAULT_ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "variational_reasoning"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "datasets"
DEFAULT_IMAGE_MAX_PIXELS = 768 * 768
DEFAULT_IMAGE_MIN_PIXELS = 32 * 32
DEFAULT_TASK_CONFIG_PATH = REPO_ROOT / "variational_reasoning" / "breakhis_task_config.yaml"


END_THINK_TAG = "</think>"


def extract_thought_prefix_until_end_think(response_text: str, *, keep_end_tag: bool) -> str:
    """Strictly extract thought as `response_text[0: ... </think>]`.

    Key properties (per repo workflow requirements):
    - Extraction ALWAYS starts from the output prefix (index 0).
    - It DOES NOT require the output to start with `<think>`.
    - It stops at the first occurrence of `</think>`.
    - If `</think>` is missing, returns an empty string (strict).
    - `keep_end_tag` controls whether `</think>` is included in the returned text.
    """

    if not response_text:
        return ""

    end_idx = response_text.find(END_THINK_TAG)
    if end_idx == -1:
        return ""

    slice_end = end_idx + len(END_THINK_TAG) if keep_end_tag else end_idx
    return response_text[:slice_end].strip()


def extract_qwen_thought_prefix(response_text: str, *, keep_end_tag: bool = True) -> str:
    """Back-compat alias.

    Historically this repo used different heuristics; now we strictly extract the
    output prefix up to `</think>`.
    """

    return extract_thought_prefix_until_end_think(response_text, keep_end_tag=keep_end_tag)


def _resolve_task_config_path(task_config_path: str | Path | None = None) -> Path:
    candidate = Path(task_config_path or DEFAULT_TASK_CONFIG_PATH).expanduser()
    if not candidate.is_absolute():
        candidate = (REPO_ROOT / candidate).resolve()
    return candidate


@lru_cache(maxsize=None)
def _load_task_config_cached(config_path: str) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return validate_task_config(config, config_path)


def load_task_config(task_config_path: str | Path | None = None) -> dict[str, Any]:
    return _load_task_config_cached(str(_resolve_task_config_path(task_config_path)))


def validate_task_config(config: dict[str, Any], config_path: str | Path | None = None) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError(f"Task config must be a mapping: {config_path}")

    task = config.get("task")
    prompts = config.get("prompts")
    if not isinstance(task, dict) or not isinstance(prompts, dict):
        raise ValueError(f"Task config must contain `task` and `prompts`: {config_path}")

    target_label_field = task.get("target_label_field")
    allowed_labels = task.get("allowed_labels")
    output_format = task.get("output_format")
    if not isinstance(target_label_field, str) or not target_label_field:
        raise ValueError(f"`task.target_label_field` must be a non-empty string: {config_path}")
    if not isinstance(allowed_labels, list) or not allowed_labels or any(not isinstance(label, str) or not label.strip() for label in allowed_labels):
        raise ValueError(f"`task.allowed_labels` must be a non-empty string list: {config_path}")
    normalized_labels = [label.strip().lower() for label in allowed_labels]
    if len(set(normalized_labels)) != len(normalized_labels):
        raise ValueError(f"`task.allowed_labels` must be unique after lowercase normalization: {config_path}")
    if not isinstance(output_format, str) or not output_format.strip():
        raise ValueError(f"`task.output_format` must be a non-empty string: {config_path}")

    shared = prompts.get("shared")
    if not isinstance(shared, dict) or not isinstance(shared.get("image_token"), str) or not shared["image_token"]:
        raise ValueError(f"`prompts.shared.image_token` must be a non-empty string: {config_path}")
    for field in ("system_parts", "user_parts"):
        parts = shared.get(field)
        if parts is not None and (not isinstance(parts, list) or any(not isinstance(part, str) for part in parts)):
            raise ValueError(f"`prompts.shared.{field}` must be a string list when provided: {config_path}")

    for prompt_style in ("posterior", "final"):
        prompt_config = prompts.get(prompt_style)
        if not isinstance(prompt_config, dict):
            raise ValueError(f"`prompts.{prompt_style}` must be a mapping: {config_path}")
        for field in ("system_parts", "user_parts"):
            parts = prompt_config.get(field)
            if not isinstance(parts, list) or any(not isinstance(part, str) for part in parts):
                raise ValueError(f"`prompts.{prompt_style}.{field}` must be a string list: {config_path}")
        if prompt_style == "posterior":
            template = prompt_config.get("true_label_template")
            if not isinstance(template, str) or not template.strip():
                raise ValueError(f"`prompts.posterior.true_label_template` must be a non-empty string: {config_path}")

    return config


def load_dataset_split(local_path: str | None, dataset_name: str | None, split: str = "train"):
    if local_path:
        dataset_path = Path(local_path).expanduser().resolve()
        if (dataset_path / "dataset_dict.json").exists() or (dataset_path / "state.json").exists():
            loaded = datasets.load_from_disk(str(dataset_path))
            return loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded

        if dataset_path.is_file() and dataset_path.suffix == ".parquet":
            return datasets.load_dataset("parquet", data_files=str(dataset_path), split=split)

        data_dir = dataset_path / "data" if (dataset_path / "data").exists() else dataset_path
        if data_dir.exists() and any(data_dir.glob("*.parquet")):
            return datasets.load_dataset("parquet", data_dir=str(data_dir), split=split)

    if not dataset_name:
        raise ValueError("Either local_path or dataset_name must be provided.")

    return datasets.load_dataset(dataset_name, split=split)


def save_dataset_as_local_parquet(dataset: datasets.Dataset, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(data_dir / "train-00000-of-00001.parquet"))
    return output_dir


def register_dataset_for_llamafactory(output_dir: Path):
    dataset_info_path = output_dir.parent / "dataset_info.json"
    if dataset_info_path.exists():
        with dataset_info_path.open("r", encoding="utf-8") as f:
            dataset_info = json.load(f)
    else:
        dataset_info = {}

    dataset_info[output_dir.name] = {
        "file_name": f"{output_dir.name}/data",
        "split": "train",
        "formatting": "sharegpt",
        "columns": {
            "messages": "messages",
            "images": "images",
        },
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
            "system_tag": "system",
        },
    }

    with dataset_info_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return dataset_info_path


def get_allowed_labels(task_config: dict[str, Any]) -> set[str]:
    return {label.strip().lower() for label in task_config["task"]["allowed_labels"]}


def normalize_target_label(label: str, task_config: dict[str, Any]) -> str:
    normalized = label.strip().lower()
    if normalized not in get_allowed_labels(task_config):
        raise ValueError(f"Invalid target label: {label}")
    return normalized


def get_target_label(sample: dict[str, Any], task_config: dict[str, Any]) -> str:
    label_field = task_config["task"]["target_label_field"]
    raw_label = sample.get(label_field)
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise ValueError(f"Sample is missing target label field `{label_field}`.")
    return normalize_target_label(raw_label, task_config)


def get_last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def parse_target_label(text: str, task_config: dict[str, Any]) -> str | None:
    # First try to extract \boxed{label}. Use the last \boxed{} occurrence.
    import re
    boxed_matches = list(re.finditer(r'\\boxed\{([^}]*)\}', text))
    if boxed_matches:
        candidate = boxed_matches[-1].group(1).strip()
    else:
        # Fall back to the last non-empty line (bare label format).
        candidate = get_last_nonempty_line(text)
    if not candidate:
        return None
    normalized = candidate.strip().lower()
    if normalized not in get_allowed_labels(task_config):
        return None
    return normalized


def extract_reasoning_text(response_text: str, task_config: dict[str, Any]) -> str:
    # Breakhis workflow requirement: strictly keep the model's thought section as
    # the output prefix ending at `</think>` (no `<think>` prefix required).
    # The breakhis workflow does not rely on `<|end_of_thought|>`, so we keep `</think>`.
    return extract_thought_prefix_until_end_think(response_text, keep_end_tag=True)


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def resolve_images(sample: dict[str, Any]) -> list[str]:
    images = [str(item) for item in ensure_list(sample.get("images")) if item]
    if images:
        return images
    image_path = sample.get("image_path")
    if image_path:
        return [str(image_path)]
    raise ValueError("Sample is missing `images` and `image_path`.")


def open_images(image_paths: list[str]) -> list[Image.Image]:
    images = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            images.append(image.convert("RGB"))
    return images


def render_prompt_parts(parts: list[str], context: dict[str, str]) -> str:
    rendered = [part.format(**context).strip() for part in parts]
    return "\n".join(part for part in rendered if part)


def build_prompt_messages(
    sample: dict[str, Any],
    *,
    task_config: dict[str, Any],
    prompt_style: str = "posterior",
    use_hint: bool = True,
) -> list[dict[str, str]]:
    shared_prompt_config = task_config["prompts"].get("shared", {})
    prompt_config = task_config["prompts"][prompt_style]
    target_label = get_target_label(sample, task_config)
    true_label_hint = ""
    if prompt_style == "posterior" and use_hint:
        true_label_hint = prompt_config["true_label_template"].format(
            target_label=target_label,
            binary_label=str(sample.get("binary_label", "")).strip().lower(),
            magnification=str(sample.get("magnification", "unknown")),
        )

    context = {
        "image_token": task_config["prompts"]["shared"]["image_token"],
        "output_format": task_config["task"]["output_format"],
        "true_label_hint": true_label_hint,
        "target_label": target_label,
        "binary_label": str(sample.get("binary_label", "")).strip().lower(),
        "magnification": str(sample.get("magnification", "unknown")),
        "sample_id": str(sample.get("sample_id", "")),
    }
    system_parts = [*shared_prompt_config.get("system_parts", []), *prompt_config["system_parts"]]
    user_parts = [*shared_prompt_config.get("user_parts", []), *prompt_config["user_parts"]]
    system_prompt = render_prompt_parts(system_parts, context)
    user_prompt = render_prompt_parts(user_parts, context)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_training_sample(
    sample: dict[str, Any],
    assistant_content: str,
    *,
    task_config: dict[str, Any],
    prompt_style: str = "final",
    use_hint: bool = False,
) -> dict[str, Any]:
    images = resolve_images(sample)
    messages = build_prompt_messages(sample, task_config=task_config, prompt_style=prompt_style, use_hint=use_hint)
    messages.append({"role": "assistant", "content": assistant_content})
    return {
        "prompt_idx": sample.get("prompt_idx"),
        "sample_id": sample.get("sample_id"),
        "image_path": images[0],
        "images": images,
        "messages": messages,
        "binary_label": sample.get("binary_label"),
        "subtype_label": sample.get("subtype_label"),
        "magnification": sample.get("magnification"),
        "source_split": sample.get("source_split"),
        "patient_or_core_id": sample.get("patient_or_core_id"),
    }


def to_processor_messages(messages: list[dict[str, str]], num_images: int) -> list[dict[str, Any]]:
    processor_messages: list[dict[str, Any]] = []
    image_inserted = False
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "user":
            text = content.replace("<image>", "").strip()
            parts: list[dict[str, Any]] = []
            if not image_inserted:
                parts.extend({"type": "image"} for _ in range(num_images))
                image_inserted = True
            if text:
                parts.append({"type": "text", "text": text})
            processor_messages.append({"role": role, "content": parts or [{"type": "text", "text": ""}]})
        else:
            processor_messages.append({"role": role, "content": content})
    return processor_messages


def resolve_model_name_or_path(model_name_or_path: str) -> str:
    candidate_path = Path(model_name_or_path).expanduser()
    if candidate_path.exists():
        return str(candidate_path.resolve())
    return model_name_or_path


def load_qwen_vl_runtime(model_name_or_path: str, image_max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS, image_min_pixels: int = DEFAULT_IMAGE_MIN_PIXELS):
    model_name_or_path = resolve_model_name_or_path(model_name_or_path)
    processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    return processor, tokenizer, model_name_or_path, image_max_pixels, image_min_pixels


def build_generation_inputs(
    sample: dict[str, Any],
    processor,
    tokenizer,
    image_max_pixels: int,
    image_min_pixels: int,
    *,
    task_config: dict[str, Any],
    prompt_style: str = "posterior",
    use_hint: bool = True,
):
    messages = build_prompt_messages(sample, task_config=task_config, prompt_style=prompt_style, use_hint=use_hint)
    image_paths = resolve_images(sample)
    pil_images = open_images(image_paths)
    processor_messages = to_processor_messages(messages, len(pil_images))

    apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template
    raw_prompt = apply_chat_template(processor_messages, add_generation_prompt=True, tokenize=False)
    prompt_inputs = processor(text=[raw_prompt], images=pil_images, return_tensors="pt")
    prompt_token_ids = prompt_inputs["input_ids"][0].tolist()
    multi_modal_data = {"image": pil_images[0] if len(pil_images) == 1 else pil_images}
    return {
        "messages": messages,
        "image_paths": image_paths,
        "pil_images": pil_images,
        "prompt_token_ids": prompt_token_ids,
        "multi_modal_data": multi_modal_data,
    }


def build_full_conversation_encoding(
    sample: dict[str, Any],
    assistant_text: str,
    processor,
    tokenizer,
    *,
    task_config: dict[str, Any],
    prompt_style: str,
    use_hint: bool,
):
    messages = build_prompt_messages(sample, task_config=task_config, prompt_style=prompt_style, use_hint=use_hint)
    image_paths = resolve_images(sample)
    pil_images = open_images(image_paths)
    processor_messages = to_processor_messages(messages, len(pil_images))
    apply_chat_template = getattr(processor, "apply_chat_template", None) or tokenizer.apply_chat_template

    prompt_text = apply_chat_template(processor_messages, add_generation_prompt=True, tokenize=False)
    full_messages = processor_messages + [{"role": "assistant", "content": assistant_text}]
    full_text = apply_chat_template(full_messages, add_generation_prompt=False, tokenize=False)

    prompt_inputs = processor(text=[prompt_text], images=pil_images, return_tensors="pt")
    full_inputs = processor(text=[full_text], images=pil_images, return_tensors="pt")
    return {
        "prompt_inputs": prompt_inputs,
        "full_inputs": full_inputs,
        "prompt_len": int(prompt_inputs["input_ids"].shape[1]),
        "full_len": int(full_inputs["input_ids"].shape[1]),
    }
