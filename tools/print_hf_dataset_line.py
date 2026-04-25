#!/usr/bin/env python3
"""Load a HuggingFace `datasets` dataset from disk and print selected rows.

This is intended for datasets saved via `Dataset.save_to_disk()` or
`DatasetDict.save_to_disk()`.

Embedded params (edit these if you don't want to pass env vars):
- PYTHON_PATH: local dataset directory
- SPLIT: e.g. 'train'
- LINE: 1-based row indices to print

Optional env vars override the embedded params:
- PYTHON_PATH
- SPLIT
- LINE  (examples: "1", "1,2,3", "1 2 3")
"""

from __future__ import annotations

import json
import os
import sys
from typing import Iterable, List


# -------------------- Embedded params --------------------
PYTHON_PATH = (
    "/root/VIAL/output/artifacts/variational_reasoning_smoke/Qwen3-VL-2B-Thinking-0-initial_logps/"
    "Qwen3-VL-2B-Thinking-0-initial_logps"
)
SPLIT = "train"
LINE = [1]  # 1-based
# --------------------------------------------------------


def _parse_line_spec(spec: str) -> List[int]:
    cleaned = spec.strip()
    if not cleaned:
        return []

    # Allow: "1,2,3" or "1 2 3" or "1, 2 3"
    tokens = [t for t in cleaned.replace(",", " ").split() if t]
    indices: List[int] = []
    for token in tokens:
        try:
            indices.append(int(token))
        except ValueError as exc:
            raise ValueError(f"Invalid LINE token: {token!r}") from exc
    return indices


def _json_dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _print_rows(dataset, one_based_indices: Iterable[int]) -> None:
    n = len(dataset)
    for one_based in one_based_indices:
        if one_based <= 0:
            raise ValueError(f"LINE must be 1-based positive integers, got {one_based}")
        zero_based = one_based - 1
        if zero_based >= n:
            print(
                f"\n--- row {one_based} (0-based {zero_based}) ---\n"
                f"[skip] out of range (dataset length={n})",
                file=sys.stderr,
            )
            continue

        row = dataset[zero_based]
        print(f"\n--- row {one_based} (0-based {zero_based}) ---")
        print(_json_dump(row))


def main() -> int:
    try:
        from datasets import Dataset, DatasetDict, load_from_disk
    except Exception as exc:  # pragma: no cover
        print(
            "Failed to import 'datasets'. Install it with: pip install datasets\n"
            f"Original error: {exc}",
            file=sys.stderr,
        )
        return 2

    python_path = os.getenv("PYTHON_PATH", PYTHON_PATH)
    split = os.getenv("SPLIT", SPLIT)

    line_env = os.getenv("LINE")
    if line_env is None:
        line_indices = LINE
    else:
        line_indices = _parse_line_spec(line_env)

    obj = load_from_disk(python_path)
    if isinstance(obj, DatasetDict):
        if split not in obj:
            available = ", ".join(sorted(obj.keys()))
            raise KeyError(f"Split {split!r} not found. Available: {available}")
        dataset = obj[split]
    elif isinstance(obj, Dataset):
        dataset = obj
    else:
        raise TypeError(f"Unexpected object type from load_from_disk: {type(obj)}")

    print(f"Loaded: {python_path}")
    print(f"Split: {split}")
    print(f"Length: {len(dataset)}")

    if not line_indices:
        print("No LINE specified; nothing to print.")
        return 0

    _print_rows(dataset, line_indices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
