from __future__ import annotations

import argparse
from pathlib import Path
import tomllib

from preprocessing.metadata import build_clean_metadata
from preprocessing.pipeline import build_sequences
from preprocessing.split import build_dataset_splits
from preprocessing.stats import build_stats_report


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path

    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()

    return (base_dir / path).resolve()


def _resolve_metadata_csv(run_all: dict, dataset_root: Path, base_dir: Path) -> Path:
    metadata_csv = run_all.get("metadata_csv")
    if metadata_csv is not None:
        return _resolve_path(str(metadata_csv), base_dir)

    shuffled = dataset_root / "csv" / "FF++_Metadata_Shuffled.csv"
    if shuffled.exists():
        return shuffled

    default_metadata = dataset_root / "csv" / "FF++_Metadata.csv"
    return default_metadata


def _load_run_all_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    run_all = raw.get("run_all")
    if not isinstance(run_all, dict):
        raise ValueError("Invalid config: missing [run_all] section")

    return run_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Data preprocessing pipeline for Spatio-Temporal Deepfake Detection",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    clean_parser = subparsers.add_parser("clean-metadata", help="Clean and normalize metadata CSV")
    clean_parser.add_argument("--dataset-root", type=Path, default=Path("FaceForensics++_C23 2"))
    clean_parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("FaceForensics++_C23 2/csv/FF++_Metadata_Shuffled.csv"),
    )
    clean_parser.add_argument("--output-csv", type=Path, default=Path("artifacts/clean_metadata.csv"))
    clean_parser.add_argument("--min-frames", type=int, default=16)
    clean_parser.add_argument("--skip-exists-check", action="store_true")

    split_parser = subparsers.add_parser("build-splits", help="Build grouped train/val/test splits")
    split_parser.add_argument("--clean-csv", type=Path, default=Path("artifacts/clean_metadata.csv"))
    split_parser.add_argument("--output-csv", type=Path, default=Path("artifacts/split_metadata.csv"))
    split_parser.add_argument("--train-ratio", type=float, default=0.7)
    split_parser.add_argument("--val-ratio", type=float, default=0.15)
    split_parser.add_argument("--test-ratio", type=float, default=0.15)
    split_parser.add_argument("--seed", type=int, default=42)

    sequence_parser = subparsers.add_parser("build-sequences", help="Extract frames and frame-difference sequences")
    sequence_parser.add_argument("--split-csv", type=Path, default=Path("artifacts/split_metadata.csv"))
    sequence_parser.add_argument("--dataset-root", type=Path, default=Path("FaceForensics++_C23 2"))
    sequence_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sequences_debug"))
    sequence_parser.add_argument("--sequence-length", type=int, default=8)
    sequence_parser.add_argument("--stride", type=int, default=2)
    sequence_parser.add_argument("--max-seq-per-video", type=int, default=8)
    sequence_parser.add_argument("--max-videos", type=int, default=0)
    sequence_parser.add_argument("--resize-width", type=int, default=224)
    sequence_parser.add_argument("--resize-height", type=int, default=224)

    run_all_parser = subparsers.add_parser("run-all", help="Run full preprocessing pipeline")
    run_all_parser.add_argument("--dataset-root", type=Path, default=Path("FaceForensics++_C23 2"))
    run_all_parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("FaceForensics++_C23 2/csv/FF++_Metadata_Shuffled.csv"),
    )
    run_all_parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    run_all_parser.add_argument("--min-frames", type=int, default=16)
    run_all_parser.add_argument("--train-ratio", type=float, default=0.7)
    run_all_parser.add_argument("--val-ratio", type=float, default=0.15)
    run_all_parser.add_argument("--test-ratio", type=float, default=0.15)
    run_all_parser.add_argument("--seed", type=int, default=42)
    run_all_parser.add_argument("--sequence-length", type=int, default=8)
    run_all_parser.add_argument("--stride", type=int, default=2)
    run_all_parser.add_argument("--max-seq-per-video", type=int, default=8)
    run_all_parser.add_argument("--max-videos", type=int, default=0)
    run_all_parser.add_argument("--resize-width", type=int, default=224)
    run_all_parser.add_argument("--resize-height", type=int, default=224)

    run_all_config_parser = subparsers.add_parser("run-all-config", help="Run full preprocessing pipeline from config file")
    run_all_config_parser.add_argument("--config", type=Path, default=Path("pipeline_config.toml"))

    report_parser = subparsers.add_parser("report-stats", help="Generate preprocessing statistics report")
    report_parser.add_argument("--clean-csv", type=Path, default=Path("artifacts/clean_metadata.csv"))
    report_parser.add_argument("--split-csv", type=Path, default=Path("artifacts/split_metadata.csv"))
    report_parser.add_argument("--sequence-csv", type=Path, default=Path("artifacts/sequences_debug/sequence_manifest.csv"))
    report_parser.add_argument("--output-md", type=Path, default=Path("artifacts/preprocessing_stats.md"))

    return parser


def run_command(args: argparse.Namespace) -> None:
    if args.command == "clean-metadata":
        build_clean_metadata(
            dataset_root=args.dataset_root,
            metadata_csv=args.metadata_csv,
            output_csv=args.output_csv,
            min_frames=args.min_frames,
            check_file_exists=not args.skip_exists_check,
        )
        print(f"Saved cleaned metadata -> {args.output_csv}")
        return

    if args.command == "build-splits":
        build_dataset_splits(
            clean_metadata_csv=args.clean_csv,
            output_csv=args.output_csv,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        print(f"Saved split metadata -> {args.output_csv}")
        return

    if args.command == "build-sequences":
        build_sequences(
            split_csv=args.split_csv,
            output_dir=args.output_dir,
            dataset_root=args.dataset_root,
            sequence_length=args.sequence_length,
            stride=args.stride,
            max_sequences_per_video=args.max_seq_per_video,
            resize_width=args.resize_width,
            resize_height=args.resize_height,
            max_videos=args.max_videos,
        )
        print(f"Saved sequence manifest -> {args.output_dir / 'sequence_manifest.csv'}")
        return

    if args.command == "run-all":
        clean_csv = args.artifact_dir / "clean_metadata.csv"
        split_csv = args.artifact_dir / "split_metadata.csv"
        sequence_dir = args.artifact_dir / "sequences"

        build_clean_metadata(
            dataset_root=args.dataset_root,
            metadata_csv=args.metadata_csv,
            output_csv=clean_csv,
            min_frames=args.min_frames,
            check_file_exists=True,
        )

        build_dataset_splits(
            clean_metadata_csv=clean_csv,
            output_csv=split_csv,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

        build_sequences(
            split_csv=split_csv,
            output_dir=sequence_dir,
            dataset_root=args.dataset_root,
            sequence_length=args.sequence_length,
            stride=args.stride,
            max_sequences_per_video=args.max_seq_per_video,
            resize_width=args.resize_width,
            resize_height=args.resize_height,
            max_videos=args.max_videos,
        )

        report_path = args.artifact_dir / "preprocessing_stats.md"
        build_stats_report(
            clean_csv=clean_csv,
            split_csv=split_csv,
            sequence_csv=sequence_dir / "sequence_manifest.csv",
            output_md=report_path,
        )

        print(f"Pipeline completed. Artifacts stored in -> {args.artifact_dir}")
        print(f"Statistics report -> {report_path}")
        return

    if args.command == "run-all-config":
        run_all = _load_run_all_config(args.config)
        base_dir = _project_root()

        artifact_dir = _resolve_path(str(run_all.get("artifact_dir", "artifacts")), base_dir)
        dataset_root = _resolve_path(str(run_all.get("dataset_root", "FaceForensics++_C23 2")), base_dir)
        metadata_csv = _resolve_metadata_csv(run_all=run_all, dataset_root=dataset_root, base_dir=base_dir)

        clean_csv = artifact_dir / "clean_metadata.csv"
        split_csv = artifact_dir / "split_metadata.csv"
        sequence_dir = artifact_dir / "sequences"

        build_clean_metadata(
            dataset_root=dataset_root,
            metadata_csv=metadata_csv,
            output_csv=clean_csv,
            min_frames=int(run_all.get("min_frames", 16)),
            check_file_exists=True,
        )

        build_dataset_splits(
            clean_metadata_csv=clean_csv,
            output_csv=split_csv,
            train_ratio=float(run_all.get("train_ratio", 0.7)),
            val_ratio=float(run_all.get("val_ratio", 0.15)),
            test_ratio=float(run_all.get("test_ratio", 0.15)),
            seed=int(run_all.get("seed", 42)),
        )

        build_sequences(
            split_csv=split_csv,
            output_dir=sequence_dir,
            dataset_root=dataset_root,
            sequence_length=int(run_all.get("sequence_length", 8)),
            stride=int(run_all.get("stride", 2)),
            max_sequences_per_video=int(run_all.get("max_seq_per_video", 8)),
            resize_width=int(run_all.get("resize_width", 224)),
            resize_height=int(run_all.get("resize_height", 224)),
            max_videos=int(run_all.get("max_videos", 0)),
        )

        report_path = artifact_dir / "preprocessing_stats.md"
        build_stats_report(
            clean_csv=clean_csv,
            split_csv=split_csv,
            sequence_csv=sequence_dir / "sequence_manifest.csv",
            output_md=report_path,
        )

        print(f"Pipeline completed. Artifacts stored in -> {artifact_dir}")
        print(f"Statistics report -> {report_path}")
        return

    if args.command == "report-stats":
        build_stats_report(
            clean_csv=args.clean_csv,
            split_csv=args.split_csv,
            sequence_csv=args.sequence_csv,
            output_md=args.output_md,
        )
        print(f"Saved statistics report -> {args.output_md}")
        return

    raise ValueError(f"Unsupported command: {args.command}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_command(args)


if __name__ == "__main__":
    main()
