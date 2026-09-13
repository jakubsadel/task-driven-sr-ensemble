"""Evaluate saved text predictions; ground truth is never passed to inference."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .inference.utils.french_lp_format import (
    challenge_score_proxy,
    normalize_lp_text,
    wrong_non_empty_chars,
)


def summarize(ground_truth: dict[str, str], predictions: dict[str, str]):
    if not ground_truth:
        raise ValueError("The ground-truth CSV contains no sequences.")
    missing = sorted(set(ground_truth) - predictions.keys())
    if missing:
        raise ValueError(f"Missing predictions for: {', '.join(missing)}")
    rows = []
    for sequence_id, label in ground_truth.items():
        gt = normalize_lp_text(label)
        pred = normalize_lp_text(predictions[sequence_id], allow_underscore=True)
        if not gt:
            raise ValueError(f"Empty ground truth for {sequence_id!r}")
        rows.append({
            "sequence_id": sequence_id,
            "ground_truth": gt,
            "prediction": pred,
            "wecr": challenge_score_proxy(gt, pred),
            "exact_match": int(gt == pred),
            "correct_characters": sum(a == b for a, b in zip(gt, pred)),
            "total_characters": len(gt),
            "wrong_characters": wrong_non_empty_chars(gt, pred),
        })
    n = len(rows)
    total_chars = sum(row["total_characters"] for row in rows)
    metrics = {
        "sequences": n,
        "mean_wecr": sum(row["wecr"] for row in rows) / n,
        "exact_match_percent": 100 * sum(row["exact_match"] for row in rows) / n,
        "character_accuracy_percent": 100 * sum(row["correct_characters"] for row in rows) / total_chars,
        "mean_wrong_characters": sum(row["wrong_characters"] for row in rows) / n,
    }
    return metrics, rows


def read_labels(path: Path, id_column: str, text_column: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {id_column, text_column}.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV requires columns {id_column!r} and {text_column!r}")
        labels = {}
        for row in reader:
            if row[id_column] is None or row[text_column] is None:
                raise ValueError(f"Incomplete CSV row at line {reader.line_num}")
            sequence_id = row[id_column].strip()
            if not sequence_id or Path(sequence_id).name != sequence_id or sequence_id in {".", ".."}:
                raise ValueError(f"Invalid sequence_id: {sequence_id!r}")
            if sequence_id in labels:
                raise ValueError(f"Duplicate sequence_id: {sequence_id!r}")
            labels[sequence_id] = row[text_column]
    return labels


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--id-column", default="sequence_id")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    args = parser.parse_args(argv)
    labels = read_labels(args.ground_truth, args.id_column, args.text_column)
    predictions = {}
    for sequence_id in labels:
        path = args.predictions_dir / sequence_id / "text.txt"
        if path.is_file():
            predictions[sequence_id] = path.read_text(encoding="utf-8").strip()
    metrics, rows = summarize(labels, predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
