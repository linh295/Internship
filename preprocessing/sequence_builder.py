from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .io_utils import ensure_dir


def sample_sequence_starts(
    num_frames: int,
    sequence_length: int,
    stride: int,
    max_sequences_per_video: int,
) -> list[int]:
    required_frames = (sequence_length - 1) * stride + 1
    if num_frames < required_frames:
        return []

    starts = list(range(0, num_frames - required_frames + 1))
    if max_sequences_per_video <= 0 or len(starts) <= max_sequences_per_video:
        return starts

    selected = np.linspace(0, len(starts) - 1, num=max_sequences_per_video, dtype=int)
    return [starts[index] for index in selected]


def decode_frame(cap: cv2.VideoCapture, frame_index: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = cap.read()
    if not success:
        return None
    return frame


def create_face_detector() -> cv2.CascadeClassifier | None:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        return None
    return detector


def align_face(frame: np.ndarray, detector: cv2.CascadeClassifier | None) -> np.ndarray:
    if detector is None:
        return frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return frame

    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
    center_x = x + w // 2
    center_y = y + h // 2
    half_side = int(max(w, h) * 0.75)

    x1 = max(center_x - half_side, 0)
    y1 = max(center_y - half_side, 0)
    x2 = min(center_x + half_side, frame.shape[1])
    y2 = min(center_y + half_side, frame.shape[0])

    cropped = frame[y1:y2, x1:x2]
    if cropped.size == 0:
        return frame
    return cropped


def save_sequence(
    cap: cv2.VideoCapture,
    frame_indices: list[int],
    output_dir: Path,
    image_size: tuple[int, int] | None,
    face_align: bool = False,
    detector: cv2.CascadeClassifier | None = None,
) -> tuple[list[str], list[str]]:
    ensure_dir(output_dir)
    frame_paths: list[str] = []
    diff_paths: list[str] = []
    previous_frame: np.ndarray | None = None

    for local_index, frame_index in enumerate(frame_indices):
        frame = decode_frame(cap, frame_index)
        if frame is None:
            return [], []

        if face_align:
            frame = align_face(frame, detector)

        if image_size is not None:
            target_width, target_height = image_size
            frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

        frame_name = f"frame_{local_index:03d}.jpg"
        frame_path = output_dir / frame_name
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(str(frame_path))

        if previous_frame is not None:
            diff = cv2.absdiff(frame, previous_frame)
            diff_name = f"diff_{local_index:03d}.jpg"
            diff_path = output_dir / diff_name
            cv2.imwrite(str(diff_path), diff)
            diff_paths.append(str(diff_path))

        previous_frame = frame

    return frame_paths, diff_paths
