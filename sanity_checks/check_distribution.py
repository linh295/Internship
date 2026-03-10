from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .utils import load_manifest


def run_distribution_checks(manifest_csv: Path, output_dir: Path) -> dict[str, Path]:
    frame = load_manifest(manifest_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_counts = frame.groupby("split", as_index=False).agg(sequences=("sequence_id", "count"))
    method_counts = frame.groupby("method", as_index=False).agg(sequences=("sequence_id", "count")).sort_values("sequences", ascending=False)
    label_counts = frame.groupby(["split", "label_str"], as_index=False).agg(sequences=("sequence_id", "count"))
    split_method_counts = frame.groupby(["split", "method"], as_index=False).agg(sequences=("sequence_id", "count"))

    paths = {
        "split_counts": output_dir / "split_counts.csv",
        "method_counts": output_dir / "method_counts.csv",
        "label_counts": output_dir / "label_counts.csv",
        "split_method_counts": output_dir / "split_method_counts.csv",
    }

    split_counts.to_csv(paths["split_counts"], index=False)
    method_counts.to_csv(paths["method_counts"], index=False)
    label_counts.to_csv(paths["label_counts"], index=False)
    split_method_counts.to_csv(paths["split_method_counts"], index=False)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distribution sanity checks for sequence dataset")
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("sanity_checks/output/distribution"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = run_distribution_checks(manifest_csv=args.manifest_csv, output_dir=args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
