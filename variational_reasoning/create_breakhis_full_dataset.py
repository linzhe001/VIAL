"""Build the full BreaKHis VLM dataset with stratified 3-way split.

Saves a DatasetDict with ``train`` (10%), ``test`` (10%), and ``reserved`` (80%)
splits, each stratified by subtype at the patient level.

All splits are saved as a single DatasetDict under ``--output_dir`` and registered
in LLaMA-Factory ``dataset_info.json`` under separate keys for each split.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import datasets

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from variational_reasoning.breakhis_vlm import (
    DEFAULT_TASK_CONFIG_PATH,
    build_training_sample,
    get_target_label,
    load_task_config,
)


DEFAULT_RAW_ROOT = "/autodl-fs/data/BreakHis_data"
DEFAULT_OUTPUT_DIR = "/autodl-fs/data/datasets/breakhis_variational_posterior"

# Split ratios (must sum to 1.0).
TRAIN_RATIO = 0.10
TEST_RATIO = 0.10
RESERVED_RATIO = 0.80


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the full BreakHis VLM dataset with stratified 3-way split."
    )
    parser.add_argument("--raw_root", type=str, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG_PATH))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--sort", action="store_true", default=True)
    return parser.parse_args()


def iter_image_paths(raw_root: Path, *, sort: bool = True):
    breast_root = raw_root / "histology_slides" / "breast"
    print(f"scan_root: {breast_root}", flush=True)
    paths = breast_root.glob("*/*/*/*/*/*.png")
    yield from sorted(paths) if sort else paths


def build_metadata_row(image_path: Path, prompt_idx: int) -> dict[str, Any]:
    parts = image_path.parts
    binary_label = parts[-6]
    subtype_label = parts[-4]
    patient_dir = parts[-3]
    magnification = parts[-2]
    sample_id = image_path.stem
    sample_id_parts = sample_id.split("-")
    patient_or_core_id = sample_id_parts[2] if len(sample_id_parts) >= 3 else patient_dir
    return {
        "sample_id": sample_id,
        "prompt_idx": prompt_idx,
        "image_path": str(image_path),
        "images": [str(image_path)],
        "messages": [],
        "binary_label": binary_label,
        "subtype_label": subtype_label,
        "magnification": magnification,
        "source_split": "full",
        "patient_or_core_id": patient_or_core_id,
    }


def build_posterior_training_row(row: dict[str, Any], task_config: dict[str, Any]) -> dict[str, Any]:
    label = get_target_label(row, task_config)
    assistant_content = f"\\boxed{{{label}}}"
    return build_training_sample(row, assistant_content, task_config=task_config, prompt_style="posterior", use_hint=True)


def patient_level_three_way_split(
    dataset: datasets.Dataset,
    train_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Split sample indices into train/test/reserved at the patient level, stratified by subtype.

    Returns (train_indices, test_indices, reserved_indices).
    """
    rng = random.Random(seed)
    reserved_ratio = 1.0 - train_ratio - test_ratio

    # Group by (subtype_label, patient_or_core_id)
    patient_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx in range(len(dataset)):
        sample = dataset[idx]
        subtype = str(sample.get("subtype_label", "unknown"))
        patient_id = str(sample.get("patient_or_core_id", f"unknown_{idx}"))
        patient_groups[(subtype, patient_id)].append(idx)

    # Per subtype: group patients
    subtype_patients: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for (subtype, patient_id), indices in patient_groups.items():
        subtype_patients[subtype].append((patient_id, indices))

    train_indices: list[int] = []
    test_indices: list[int] = []
    reserved_indices: list[int] = []

    for subtype in sorted(subtype_patients.keys()):
        patients = subtype_patients[subtype]
        patients_sorted = sorted(patients, key=lambda x: x[0])
        rng.shuffle(patients_sorted)

        n_total = len(patients_sorted)
        n_train = max(1, round(n_total * train_ratio))
        n_test = max(1, round(n_total * test_ratio))
        n_reserved = n_total - n_train - n_test

        # Ensure at least 1 patient per split if there are enough patients
        if n_reserved < 0:
            n_test = n_total - n_train
            n_reserved = 0

        train_patients = patients_sorted[:n_train]
        test_patients = patients_sorted[n_train:n_train + n_test]
        reserved_patients = patients_sorted[n_train + n_test:]

        for _, indices in train_patients:
            train_indices.extend(indices)
        for _, indices in test_patients:
            test_indices.extend(indices)
        for _, indices in reserved_patients:
            reserved_indices.extend(indices)

    return sorted(train_indices), sorted(test_indices), sorted(reserved_indices)


def register_three_way_dataset(output_dir: Path) -> Path:
    """Register all three splits in ``dataset_info.json`` under separate names.

    Format:
        breakhis_variational_posterior      -> train split
        breakhis_variational_posterior_test -> test split
        breakhis_variational_posterior_reserved -> reserved split
    """
    dataset_info_path = output_dir.parent / "dataset_info.json"
    if dataset_info_path.exists():
        with dataset_info_path.open("r", encoding="utf-8") as f:
            dataset_info = json.load(f)
    else:
        dataset_info = {}

    base_name = output_dir.name
    common = {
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

    for split_name, info_key in [
        ("train", base_name),
        ("test", f"{base_name}_test"),
        ("reserved", f"{base_name}_reserved"),
    ]:
        dataset_info[info_key] = {
            "file_name": f"{base_name}/{split_name}",
            **common,
        }

    with dataset_info_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return dataset_info_path


def main():
    args = parse_args()
    raw_root = Path(args.raw_root).expanduser().resolve()
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw BreakHis root does not exist: {raw_root}")

    task_config = load_task_config(args.task_config)
    rows = []
    for idx, image_path in enumerate(iter_image_paths(raw_root, sort=args.sort)):
        metadata_row = build_metadata_row(image_path, idx)
        row = build_posterior_training_row(metadata_row, task_config)
        rows.append(row)
        if args.max_samples is not None and len(rows) >= args.max_samples:
            break

    if not rows:
        raise ValueError(f"No PNG images found under {raw_root}")

    full_dataset = datasets.Dataset.from_list(rows)
    print(f"total rows: {len(full_dataset)}")

    # Stratified 3-way split at the patient level
    train_idx, test_idx, reserved_idx = patient_level_three_way_split(
        full_dataset, TRAIN_RATIO, TEST_RATIO, seed=42,
    )
    print(f"train={len(train_idx)}  test={len(test_idx)}  reserved={len(reserved_idx)}")

    train_ds = full_dataset.select(train_idx)
    test_ds = full_dataset.select(test_idx)
    reserved_ds = full_dataset.select(reserved_idx)

    # Save DatasetDict (single file with splits)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    datadict = datasets.DatasetDict({
        "train": train_ds,
        "test": test_ds,
        "reserved": reserved_ds,
    })
    datadict.save_to_disk(str(output_dir))

    # Register in LLaMA-Factory dataset_info.json
    dataset_info_path = register_three_way_dataset(output_dir)

    # Print split statistics
    for split_name, ds in [("train", train_ds), ("test", test_ds), ("reserved", reserved_ds)]:
        subtype_counts = Counter(str(s.get("subtype_label", "")) for s in ds)
        binary_counts = Counter(str(s.get("binary_label", "")) for s in ds)
        print(f"\n{split_name}:")
        print(f"  rows: {len(ds)}")
        print(f"  binary: {dict(sorted(binary_counts.items()))}")
        print(f"  subtype: {dict(sorted(subtype_counts.items()))}")

    print(f"\nsaved DatasetDict: {output_dir}")
    print(f"dataset_info: {dataset_info_path}")


if __name__ == "__main__":
    main()
