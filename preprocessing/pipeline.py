from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from .io_utils import ensure_dir, write_jsonl
from .sequence_builder import create_face_detector, sample_sequence_starts, save_sequence


def _to_relative(path: str, base: Path) -> str:
    absolute = Path(path)
    try:
        return str(absolute.relative_to(base))
    except ValueError:
        return str(absolute)


def build_sequences(
    split_csv: Path,
    output_dir: Path,
    dataset_root: Path,
    sequence_length: int = 8,
    stride: int = 2,
    max_sequences_per_video: int = 8,
    resize_width: int | None = 224,
    resize_height: int | None = 224,
    max_videos: int = 0,
    face_align: bool = False,
) -> pd.DataFrame:
    frame = pd.read_csv(split_csv)
    required_columns = {"video_abs_path", "video_rel_path", "video_id", "method", "label", "label_str", "split", "num_frames"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        missing_sorted = ", ".join(sorted(missing_columns))
        raise ValueError(f"split CSV missing required columns: {missing_sorted}")

    image_size = None
    if resize_width is not None and resize_height is not None:
        image_size = (resize_width, resize_height)

    records: list[dict] = []
    detector = create_face_detector() if face_align else None

    if max_videos > 0:
        frame = frame.head(max_videos)

    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="Building sequence dataset"):
        video_path = Path(str(row.video_abs_path))
        if not video_path.exists():
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue

        starts = sample_sequence_starts(
            num_frames=int(row.num_frames),
            sequence_length=sequence_length,
            stride=stride,
            max_sequences_per_video=max_sequences_per_video,
        )

        for sequence_index, start in enumerate(starts):
            frame_indices = [start + step * stride for step in range(sequence_length)]
            sequence_id = f"{row.video_id}_s{sequence_index:03d}"
            sequence_dir = output_dir / str(row.split) / str(row.method) / str(row.video_id) / f"seq_{sequence_index:03d}"
            frame_paths, diff_paths = save_sequence(
                cap=cap,
                frame_indices=frame_indices,
                output_dir=sequence_dir,
                image_size=image_size,
                face_align=face_align,
                detector=detector,
            )
            if not frame_paths or len(diff_paths) != sequence_length - 1:
                continue

            records.append(
                {
                    "sequence_id": sequence_id,
                    "split": str(row.split),
                    "method": str(row.method),
                    "label": int(row.label),
                    "label_str": str(row.label_str),
                    "video_id": str(row.video_id),
                    "video_rel_path": str(row.video_rel_path),
                    "frame_indices": ";".join(str(index) for index in frame_indices),
                    "frame_paths": ";".join(_to_relative(path, output_dir) for path in frame_paths),
                    "diff_paths": ";".join(_to_relative(path, output_dir) for path in diff_paths),
                    "num_frames": sequence_length,
                    "num_diffs": sequence_length - 1,
                }
            )

        cap.release()

    ensure_dir(output_dir)
    sequence_frame = pd.DataFrame.from_records(records)
    csv_path = output_dir / "sequence_manifest.csv"
    jsonl_path = output_dir / "sequence_manifest.jsonl"
    sequence_frame.to_csv(csv_path, index=False)
    write_jsonl(jsonl_path, records)
    return sequence_frame
