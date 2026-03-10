from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .utils import extract_sequence_paths, load_manifest, parse_path_list


def _parse_indices(index_text: str) -> list[int]:
    if pd.isna(index_text) or not str(index_text).strip():
        return []
    return [int(token.strip()) for token in str(index_text).split(";") if token.strip()]


def _expected_label(method: str) -> int:
    if method == "original":
        return 0
    return 1


def run_sequence_checks(manifest_csv: Path, sequence_root: Path, output_dir: Path) -> Path:
    frame = load_manifest(manifest_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    issues: list[dict] = []

    for row in frame.itertuples(index=False):
        row_series = pd.Series(row._asdict())
        sequence_id = str(row_series["sequence_id"])

        frame_indices = _parse_indices(str(row_series["frame_indices"]))
        declared_num_frames = int(row_series["num_frames"])
        declared_num_diffs = int(row_series["num_diffs"])
        label = int(row_series["label"])
        method = str(row_series["method"])

        paths = extract_sequence_paths(row_series, sequence_root=sequence_root)
        frame_count = len(paths.frame_paths)
        diff_count = len(paths.diff_paths)

        if frame_count != declared_num_frames:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "frame_count_mismatch",
                "detail": f"declared={declared_num_frames}, actual={frame_count}",
            })

        if diff_count != declared_num_diffs:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "diff_count_mismatch",
                "detail": f"declared={declared_num_diffs}, actual={diff_count}",
            })

        missing_frames = [str(path) for path in paths.frame_paths if not path.exists()]
        if missing_frames:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "missing_frame_files",
                "detail": f"count={len(missing_frames)}",
            })

        missing_diffs = [str(path) for path in paths.diff_paths if not path.exists()]
        if missing_diffs:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "missing_diff_files",
                "detail": f"count={len(missing_diffs)}",
            })

        if frame_indices and len(frame_indices) != frame_count:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "frame_indices_count_mismatch",
                "detail": f"indices={len(frame_indices)}, frames={frame_count}",
            })

        if len(frame_indices) >= 2:
            gaps = [frame_indices[i + 1] - frame_indices[i] for i in range(len(frame_indices) - 1)]
            if len(set(gaps)) > 1:
                issues.append({
                    "sequence_id": sequence_id,
                    "issue_type": "non_constant_stride",
                    "detail": f"gaps={gaps}",
                })

        expected_label = _expected_label(method)
        if label != expected_label:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "label_method_mismatch",
                "detail": f"method={method}, expected={expected_label}, actual={label}",
            })

        label_str = str(row_series["label_str"]).upper()
        if label_str == "REAL" and label != 0:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "label_str_mismatch",
                "detail": f"label_str={label_str}, label={label}",
            })
        if label_str == "FAKE" and label != 1:
            issues.append({
                "sequence_id": sequence_id,
                "issue_type": "label_str_mismatch",
                "detail": f"label_str={label_str}, label={label}",
            })

    report_path = output_dir / "sequence_issues.csv"
    pd.DataFrame(issues, columns=["sequence_id", "issue_type", "detail"]).to_csv(report_path, index=False)
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sequence and label integrity checks")
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("sanity_checks/output/sequence"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report_path = run_sequence_checks(
        manifest_csv=args.manifest_csv,
        sequence_root=args.sequence_root,
        output_dir=args.output_dir,
    )
    print(f"Saved sequence issues report -> {report_path}")


if __name__ == "__main__":
    main()
