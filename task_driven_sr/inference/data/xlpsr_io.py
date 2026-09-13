from __future__ import annotations

import csv
import re
from pathlib import Path


VALID_TEXT_RE = re.compile(r"^[A-Z0-9_]+$")
VALID_SEQUENCE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _validate_sequence_id(sequence_id: str) -> str:
    value = str(sequence_id).strip()
    if not value:
        raise ValueError("Empty sequence_id")
    if value in {".", ".."} or not VALID_SEQUENCE_RE.fullmatch(value):
        raise ValueError(f"Invalid sequence_id {sequence_id!r}")
    return value


def load_sequence_ids(input_dir: Path | str) -> list[str]:
    input_path = Path(input_dir)
    csv_path = input_path / "all_sequences.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing input sequence CSV: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [field.strip() for field in (reader.fieldnames or [])]
        if fieldnames != ["sequence_id"]:
            raise ValueError(
                f"Expected all_sequences.csv header ['sequence_id'], got {fieldnames!r}"
            )

        sequence_ids: list[str] = []
        seen: set[str] = set()
        for row_index, row in enumerate(reader, start=2):
            sequence_id = _validate_sequence_id(str(row.get("sequence_id", "")))
            if sequence_id in seen:
                raise ValueError(f"Duplicate sequence_id {sequence_id!r} at CSV row {row_index}")
            sequence_ids.append(sequence_id)
            seen.add(sequence_id)

    if not sequence_ids:
        raise ValueError(f"No sequence_id rows found in {csv_path}")
    return sequence_ids


def list_sequence_frames(input_dir: Path | str, sequence_id: str) -> list[Path]:
    input_path = Path(input_dir)
    safe_sequence_id = _validate_sequence_id(sequence_id)
    sequence_dir = input_path / safe_sequence_id
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"Missing sequence folder for {safe_sequence_id}: {sequence_dir}")

    frames = sorted(
        path for path in sequence_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png"
    )
    if not frames:
        raise ValueError(f"No PNG frames found in sequence {safe_sequence_id}: {sequence_dir}")
    return frames


def ensure_sequence_output(output_dir: Path | str, sequence_id: str) -> Path:
    safe_sequence_id = _validate_sequence_id(sequence_id)
    sequence_dir = Path(output_dir) / safe_sequence_id
    sequence_dir.mkdir(parents=True, exist_ok=True)
    return sequence_dir


def normalize_plate_text(text: str, default_length: int = 7) -> str:
    if default_length not in (7, 8):
        raise ValueError(f"default_length must be 7 or 8, got {default_length}")

    compact = "".join(char for char in str(text).upper() if not char.isspace() and char != "-")
    cleaned = "".join(char if VALID_TEXT_RE.fullmatch(char) else "_" for char in compact)
    if not cleaned:
        return "_" * default_length

    if len(cleaned) in (7, 8):
        return cleaned
    if len(cleaned) < 7:
        return cleaned.ljust(default_length, "_")
    return cleaned[:8]


def write_text(output_dir: Path | str, sequence_id: str, text: str, default_length: int = 7) -> Path:
    sequence_dir = ensure_sequence_output(output_dir, sequence_id)
    text_path = sequence_dir / "text.txt"
    text_path.write_text(
        normalize_plate_text(text, default_length=default_length) + "\n",
        encoding="utf-8",
    )
    return text_path


def _validate_png(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing sr.png: {path}")
    with path.open("rb") as handle:
        signature = handle.read(len(PNG_SIGNATURE))
    if signature != PNG_SIGNATURE:
        raise ValueError(f"Invalid sr.png PNG signature: {path}")


def _read_single_text_line(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing text.txt: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ValueError(f"Invalid text.txt line count in {path}: expected 1, got {len(lines)}")
    return lines[0].strip()


def validate_plate_text(text: str) -> bool:
    return len(text) in (7, 8) and VALID_TEXT_RE.fullmatch(text) is not None


def validate_output_tree(input_dir: Path | str, output_dir: Path | str) -> list[str]:
    sequence_ids = load_sequence_ids(input_dir)
    output_path = Path(output_dir)
    for sequence_id in sequence_ids:
        safe_sequence_id = _validate_sequence_id(sequence_id)
        sequence_output = output_path / safe_sequence_id
        if not sequence_output.is_dir():
            raise FileNotFoundError(f"Missing output sequence folder: {sequence_output}")

        _validate_png(sequence_output / "sr.png")
        text = _read_single_text_line(sequence_output / "text.txt")
        if not validate_plate_text(text):
            raise ValueError(
                f"Invalid text.txt for {safe_sequence_id}: expected 7/8 chars from A-Z, 0-9, _, got {text!r}"
            )
    return sequence_ids
