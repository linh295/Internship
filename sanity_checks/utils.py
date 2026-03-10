from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class SequencePaths:
    frame_paths: list[Path]
    diff_paths: list[Path]


def parse_path_list(value: str) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def to_absolute_path(path_value: str, sequence_root: Path) -> Path:
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return sequence_root / candidate


def load_manifest(manifest_csv: Path) -> pd.DataFrame:
    frame = pd.read_csv(manifest_csv)
    required_columns = {
        "sequence_id",
        "split",
        "method",
        "label",
        "label_str",
        "video_id",
        "frame_indices",
        "frame_paths",
        "diff_paths",
        "num_frames",
        "num_diffs",
    }
    missing = required_columns - set(frame.columns)
    if missing:
        missing_sorted = ", ".join(sorted(missing))
        raise ValueError(f"Missing columns in manifest: {missing_sorted}")
    return frame


def extract_sequence_paths(row: pd.Series, sequence_root: Path) -> SequencePaths:
    frame_rel_paths = parse_path_list(str(row["frame_paths"]))
    diff_rel_paths = parse_path_list(str(row["diff_paths"]))
    frame_paths = [to_absolute_path(path, sequence_root) for path in frame_rel_paths]
    diff_paths = [to_absolute_path(path, sequence_root) for path in diff_rel_paths]
    return SequencePaths(frame_paths=frame_paths, diff_paths=diff_paths)
