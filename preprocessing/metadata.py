from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .io_utils import ensure_dir


KNOWN_METHODS = {
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "DeepFakeDetection",
}


def _drop_unnamed_columns(frame: pd.DataFrame) -> pd.DataFrame:
    unnamed_columns = [column for column in frame.columns if column.startswith("Unnamed")]
    if unnamed_columns:
        frame = frame.drop(columns=unnamed_columns)
    return frame


def infer_method(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if not parts:
        return "unknown"
    method = parts[0]
    if method not in KNOWN_METHODS:
        return "unknown"
    return method


def normalize_label(label: str) -> int:
    upper = str(label).strip().upper()
    if upper == "REAL":
        return 0
    if upper == "FAKE":
        return 1
    raise ValueError(f"Unsupported label value: {label}")


def build_clean_metadata(
    dataset_root: Path,
    metadata_csv: Path,
    output_csv: Path,
    min_frames: int = 0,
    keep_methods: Iterable[str] | None = None,
    check_file_exists: bool = True,
) -> pd.DataFrame:
    frame = pd.read_csv(metadata_csv)
    frame = _drop_unnamed_columns(frame)

    required_columns = {"File Path", "Label", "Frame Count", "Width", "Height"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        missing_sorted = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns in metadata CSV: {missing_sorted}")

    frame = frame.copy()
    frame["video_rel_path"] = frame["File Path"].astype(str)
    frame["video_abs_path"] = frame["video_rel_path"].map(lambda value: str(dataset_root / value))
    frame["label_str"] = frame["Label"].astype(str).str.upper()
    frame["label"] = frame["label_str"].map(normalize_label)
    frame["method"] = frame["video_rel_path"].map(infer_method)
    frame["video_id"] = frame["video_rel_path"].map(lambda value: Path(value).stem)
    frame["num_frames"] = frame["Frame Count"].astype(int)
    frame["width"] = frame["Width"].astype(int)
    frame["height"] = frame["Height"].astype(int)

    frame = frame[frame["num_frames"] >= min_frames]

    if keep_methods is not None:
        keep_set = {method.strip() for method in keep_methods}
        frame = frame[frame["method"].isin(keep_set)]

    if check_file_exists:
        frame["video_exists"] = frame["video_abs_path"].map(lambda value: Path(value).exists())
        frame = frame[frame["video_exists"]]
    else:
        frame["video_exists"] = True

    frame = frame.reset_index(drop=True)
    frame["sample_id"] = frame.index.astype(int)

    output_columns = [
        "sample_id",
        "video_rel_path",
        "video_abs_path",
        "video_id",
        "method",
        "label",
        "label_str",
        "num_frames",
        "width",
        "height",
        "video_exists",
    ]
    clean = frame[output_columns]

    ensure_dir(output_csv.parent)
    clean.to_csv(output_csv, index=False)
    return clean
