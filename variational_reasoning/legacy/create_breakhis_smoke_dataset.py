import argparse
import json
from pathlib import Path

import datasets


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=1)
    return parser.parse_args()


def iter_image_paths(raw_root: Path):
    breast_root = raw_root / "histology_slides" / "breast"
    print(f"scan_root: {breast_root}", flush=True)
    yield from breast_root.glob("*/*/*/*/*/*.png")


def build_row(image_path: Path, prompt_idx: int) -> dict:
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
        "source_split": "smoke",
        "patient_or_core_id": patient_or_core_id,
    }


def save_dataset_as_local_parquet(dataset: datasets.Dataset, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(data_dir / "train-00000-of-00001.parquet"))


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


def main():
    args = parse_args()
    raw_root = Path(args.raw_root).expanduser().resolve()
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw BreakHis root does not exist: {raw_root}")

    rows = []
    for idx, image_path in enumerate(iter_image_paths(raw_root)):
        print(f"first_image_found: {image_path}", flush=True)
        rows.append(build_row(image_path, idx))
        if len(rows) >= args.max_samples:
            break

    if not rows:
        raise ValueError(f"No PNG images found under {raw_root}")

    dataset = datasets.Dataset.from_list(rows)
    output_dir = Path(args.output_dir).expanduser().resolve()
    save_dataset_as_local_parquet(dataset, output_dir)
    dataset_info_path = register_dataset_for_llamafactory(output_dir)
    print(f"saved smoke dataset: {output_dir}")
    print(f"registered dataset info: {dataset_info_path}")
    print(f"rows: {len(rows)}")
    print(f"first_image: {rows[0]['image_path']}")


if __name__ == "__main__":
    main()
