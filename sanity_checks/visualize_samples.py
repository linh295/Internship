from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from .utils import extract_sequence_paths, load_manifest


def _put_text(image: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = image.copy()
    y = 24
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        y += 22
    return canvas


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def _read_or_blank(path: Path, shape: tuple[int, int] = (256, 256)) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        blank = np.zeros((shape[1], shape[0], 3), dtype=np.uint8)
        cv2.putText(blank, "MISSING", (24, shape[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        return blank
    return image


def _make_panel(frame_prev: np.ndarray, frame_curr: np.ndarray, diff_img: np.ndarray, metadata_lines: list[str]) -> np.ndarray:
    target_h, target_w = 256, 256
    frame_prev = cv2.resize(frame_prev, (target_w, target_h))
    frame_curr = cv2.resize(frame_curr, (target_w, target_h))
    diff_img = cv2.resize(diff_img, (target_w, target_h))

    diff_gray = cv2.cvtColor(diff_img, cv2.COLOR_BGR2GRAY)
    heat = cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET)

    top = np.hstack([frame_prev, frame_curr])
    bottom = np.hstack([_to_bgr(diff_gray), heat])
    panel = np.vstack([top, bottom])

    return _put_text(panel, metadata_lines)


def build_visualizations(
    manifest_csv: Path,
    sequence_root: Path,
    output_dir: Path,
    num_samples: int,
    seed: int,
) -> None:
    frame = load_manifest(manifest_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(frame) == 0:
        raise ValueError("Sequence manifest is empty, cannot visualize samples")

    random_generator = random.Random(seed)
    chosen_indices = list(range(len(frame)))
    random_generator.shuffle(chosen_indices)
    chosen_indices = chosen_indices[: min(num_samples, len(chosen_indices))]

    for rank, index in enumerate(chosen_indices, start=1):
        row = frame.iloc[index]
        paths = extract_sequence_paths(row, sequence_root=sequence_root)
        if len(paths.frame_paths) < 2:
            continue

        diff_index = min(0, len(paths.diff_paths) - 1)

        frame_prev = _read_or_blank(paths.frame_paths[0])
        frame_curr = _read_or_blank(paths.frame_paths[1])
        if paths.diff_paths:
            diff_img = _read_or_blank(paths.diff_paths[diff_index])
        else:
            diff_img = cv2.absdiff(frame_curr, frame_prev)

        metadata_lines = [
            f"seq={row['sequence_id']}",
            f"split={row['split']} | method={row['method']}",
            f"label={row['label_str']} ({row['label']})",
            "top: frame_t-1 | frame_t",
            "bottom: diff_gray | diff_heatmap",
        ]

        panel = _make_panel(frame_prev=frame_prev, frame_curr=frame_curr, diff_img=diff_img, metadata_lines=metadata_lines)
        output_path = output_dir / f"sample_{rank:03d}_{row['sequence_id']}.jpg"
        cv2.imwrite(str(output_path), panel)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visual sanity checks for sequence dataset")
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("sanity_checks/output/visual"))
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_visualizations(
        manifest_csv=args.manifest_csv,
        sequence_root=args.sequence_root,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    print(f"Saved visual sanity samples -> {args.output_dir}")


if __name__ == "__main__":
    main()
