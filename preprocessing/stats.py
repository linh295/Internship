from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io_utils import ensure_dir


def _to_markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "| empty |\n| --- |\n| true |"

    columns = [str(column) for column in frame.columns.tolist()]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows: list[str] = []
    for row in frame.itertuples(index=False):
        values = [str(value) for value in row]
        rows.append("| " + " | ".join(values) + " |")

    return "\n".join([header, separator, *rows])


def build_stats_report(
    clean_csv: Path,
    split_csv: Path,
    sequence_csv: Path | None,
    output_md: Path,
) -> str:
    clean = pd.read_csv(clean_csv)
    split = pd.read_csv(split_csv)
    sequence = None
    if sequence_csv is not None and sequence_csv.exists():
        sequence = pd.read_csv(sequence_csv)

    summary_rows: list[dict] = [
        {"metric": "videos_total", "value": int(len(clean))},
        {"metric": "videos_real", "value": int((clean["label"] == 0).sum())},
        {"metric": "videos_fake", "value": int((clean["label"] == 1).sum())},
        {"metric": "avg_frames_per_video", "value": round(float(clean["num_frames"].mean()), 2)},
        {"metric": "min_frames", "value": int(clean["num_frames"].min())},
        {"metric": "max_frames", "value": int(clean["num_frames"].max())},
    ]

    if sequence is not None and not sequence.empty:
        summary_rows.extend(
            [
                {"metric": "sequences_total", "value": int(len(sequence))},
                {"metric": "sequence_length", "value": int(sequence["num_frames"].iloc[0])},
                {"metric": "diffs_per_sequence", "value": int(sequence["num_diffs"].iloc[0])},
            ]
        )

    summary_table = pd.DataFrame(summary_rows)
    split_table = split.groupby("split", as_index=False).agg(videos=("sample_id", "count"))
    split_label_table = pd.crosstab(split["split"], split["label_str"]).reset_index()
    method_table = clean.groupby("method", as_index=False).agg(videos=("sample_id", "count")).sort_values("videos", ascending=False)

    report_lines = [
        "# Preprocessing Statistics Report",
        "",
        "## Summary",
        _to_markdown_table(summary_table),
        "",
        "## Split Distribution",
        _to_markdown_table(split_table),
        "",
        "## Split vs Label",
        _to_markdown_table(split_label_table),
        "",
        "## Method Distribution",
        _to_markdown_table(method_table),
    ]

    if sequence is not None and not sequence.empty:
        sequence_split_table = sequence.groupby("split", as_index=False).agg(sequences=("sequence_id", "count"))
        sequence_method_table = sequence.groupby("method", as_index=False).agg(sequences=("sequence_id", "count")).sort_values("sequences", ascending=False)
        report_lines.extend(
            [
                "",
                "## Sequence Distribution",
                _to_markdown_table(sequence_split_table),
                "",
                "## Sequence by Method",
                _to_markdown_table(sequence_method_table),
            ]
        )

    report_text = "\n".join(report_lines) + "\n"

    ensure_dir(output_md.parent)
    output_md.write_text(report_text, encoding="utf-8")
    return report_text
