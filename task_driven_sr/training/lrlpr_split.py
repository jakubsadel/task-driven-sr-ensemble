"""Build the plate-disjoint RESTORE manifest from the official LRLPR-26 tree."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


VAL_TARGET = {("A", "Brazilian"): 500, ("A", "Mercosur"): 500,
              ("B", "Brazilian"): 200, ("B", "Mercosur"): 800}


@dataclass
class Track:
    scene_relpath: str
    scenario: str
    layout: str
    plate_text: str
    split: str
    prior_diagnostic: bool = False


def read_track(root, path, scenario, split):
    record = json.loads((path / "annotations.json").read_bytes())
    label, layout = record["plate_text"].strip(), record["plate_layout"]
    if not label or (scenario, layout) not in VAL_TARGET:
        raise ValueError(f"Invalid plate or layout in {path}")
    if split == "train" and layout != path.parent.name:
        raise ValueError(f"Layout disagrees with the source folder in {path}")
    return Track(path.relative_to(root).as_posix(), scenario, layout, label, split)


def build_manifest(root):
    tracks = []
    for scenario in ("A", "B"):
        folder = root / "train" / f"Scenario-{scenario}"
        paths = sorted(folder.glob("*/track_*"))
        if not paths:
            raise ValueError(f"No training tracks in {folder}")
        tracks.extend(read_track(root, path, scenario, "train") for path in paths)
    tests = [read_track(root, path, "B", "test") for path in sorted((root / "test").glob("track_*"))]
    if not tests:
        raise ValueError(f"No official test tracks in {root / 'test'}")
    test_plates = {row.plate_text for row in tests}
    groups = defaultdict(list)
    for row in tracks:
        if row.plate_text in test_plates:
            row.split = "excluded_test_overlap"
        else:
            groups[row.plate_text].append(row)

    # Reconstruct the paired diagnostic already used to compare degradation profiles.
    # Its tracks were sorted by relative path with the known test duplicate removed.
    diagnostic_rng = np.random.default_rng(42)
    protected = set()
    for scenario in ("A", "B"):
        pool = [r for r in tracks if r.scenario == scenario and Path(r.scene_relpath).name != "track_12641"]
        for index in diagnostic_rng.choice(len(pool), 256, replace=False):
            row = pool[index]
            row.prior_diagnostic = True
            protected.add(row.plate_text)

    # A stable pseudo-random order independent of filesystem traversal and Python's hash seed.
    def plate_rank(label):
        return hashlib.sha256(f"restore-lrlpr-v1/42/{label}".encode()).digest()

    remaining = Counter(VAL_TARGET)
    for label in sorted(groups.keys() - protected, key=plate_rank):
        group = groups[label]
        cells = Counter((r.scenario, r.layout) for r in group)
        if all(count <= remaining[cell] for cell, count in cells.items()):
            remaining.subtract(cells)
            for row in group:
                row.split = "val"
    if any(remaining.values()):
        raise ValueError(f"Could not fill validation quotas with whole plate groups: {dict(remaining)}")
    return tracks + tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted LRLPR-26 directory")
    parser.add_argument("manifest", type=Path, help="Destination CSV")
    args = parser.parse_args()
    rows = build_manifest(args.root)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.manifest.parent, newline="", encoding="utf-8", delete=False) as out:
        writer = csv.DictWriter(out, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    Path(out.name).replace(args.manifest)


if __name__ == "__main__":
    main()
