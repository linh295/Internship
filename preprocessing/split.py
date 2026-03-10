from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .io_utils import ensure_dir


def infer_group_id(method: str, video_id: str) -> str:
    if method == "original":
        return video_id

    if "__" in video_id:
        return video_id.split("__", maxsplit=1)[0]

    parts = video_id.split("_")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        pair = sorted([parts[0], parts[1]])
        return f"pair_{pair[0]}_{pair[1]}"

    return parts[0]


def _split_list(values: list[str], train_ratio: float, val_ratio: float) -> tuple[set[str], set[str], set[str]]:
    total = len(values)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_values = set(values[:train_count])
    val_values = set(values[train_count : train_count + val_count])
    test_values = set(values[train_count + val_count :])
    return train_values, val_values, test_values


def build_dataset_splits(
    clean_metadata_csv: Path,
    output_csv: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must be 1.0")

    frame = pd.read_csv(clean_metadata_csv)
    if "method" not in frame.columns or "video_id" not in frame.columns or "label" not in frame.columns:
        raise ValueError("clean metadata must contain method, video_id, and label columns")

    frame = frame.copy()
    frame["group_id"] = frame.apply(
        lambda row: infer_group_id(str(row["method"]), str(row["video_id"])),
        axis=1,
    )

    random_generator = random.Random(seed)
    label_to_groups: dict[int, list[str]] = {}

    grouped = frame.groupby(["label", "group_id"], as_index=False).size()
    for label, group_frame in grouped.groupby("label"):
        groups = group_frame["group_id"].tolist()
        random_generator.shuffle(groups)
        label_to_groups[int(label)] = groups

    train_groups: set[str] = set()
    val_groups: set[str] = set()
    test_groups: set[str] = set()

    for groups in label_to_groups.values():
        train_subset, val_subset, test_subset = _split_list(groups, train_ratio=train_ratio, val_ratio=val_ratio)
        train_groups.update(train_subset)
        val_groups.update(val_subset)
        test_groups.update(test_subset)

    def assign_split(group_id: str) -> str:
        if group_id in train_groups:
            return "train"
        if group_id in val_groups:
            return "val"
        return "test"

    frame["split"] = frame["group_id"].map(assign_split)

    ensure_dir(output_csv.parent)
    frame.to_csv(output_csv, index=False)
    return frame
