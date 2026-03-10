from __future__ import annotations

import argparse
from pathlib import Path

from .check_distribution import run_distribution_checks
from .check_sequences import run_sequence_checks
from .visualize_samples import build_visualizations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run all dataset sanity checks")
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("sanity_checks/output"))
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    visual_dir = output_root / "visual"
    distribution_dir = output_root / "distribution"
    sequence_dir = output_root / "sequence"

    build_visualizations(
        manifest_csv=args.manifest_csv,
        sequence_root=args.sequence_root,
        output_dir=visual_dir,
        num_samples=args.num_samples,
        seed=args.seed,
    )

    run_distribution_checks(manifest_csv=args.manifest_csv, output_dir=distribution_dir)

    issue_report = run_sequence_checks(
        manifest_csv=args.manifest_csv,
        sequence_root=args.sequence_root,
        output_dir=sequence_dir,
    )

    print(f"Sanity checks done -> {output_root}")
    print(f"Visual samples -> {visual_dir}")
    print(f"Distribution CSVs -> {distribution_dir}")
    print(f"Sequence issues -> {issue_report}")


if __name__ == "__main__":
    main()
