"""Write real LR frames and synthetic bursts of one profile for paired LRLPR calibration.

``--tracks diagnostic`` takes the 256 + 256 training rows marked ``prior_diagnostic``.
``--tracks holdout`` uses the frozen v5 list of 256 training plates per scenario.
"""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from task_driven_sr.synthesis import load_profiles, synthesize_burst

HOLDOUT = Path(__file__).with_name("lrlpr-holdout-v1.txt")


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def frozen_holdout(study, rows):
    by_path = {row["scene_relpath"]: row for row in rows}
    if len(by_path) != len(rows):
        raise ValueError("Duplicate scene paths in the split manifest")
    paths = HOLDOUT.read_text(encoding="utf-8").splitlines()
    missing = set(paths) - by_path.keys()
    if missing:
        raise ValueError(f"Frozen holdout track missing from the split manifest: {min(missing)}")
    tracks = [by_path[path] for path in paths]
    plates = {row["plate_text"] for row in tracks}
    if "" in plates or len(plates) != len(tracks):
        raise ValueError("Expected one distinct plate per frozen holdout track")

    excluded = {row["plate_text"] for row in rows if row["split"] != "train" or row["prior_diagnostic"] == "True"}
    if overlap := plates & excluded:
        raise ValueError(f"Frozen holdout overlaps diagnostic or non-training plates: {min(overlap)}")
    for samples in sorted((study / "pilot").glob("*/samples.csv")):
        with samples.open(newline="") as stream:
            pilot_plates = {row["plate_text"] for row in csv.DictReader(stream)}
        if overlap := plates & pilot_plates:
            raise ValueError(f"Frozen holdout overlaps {samples}: {min(overlap)}")
    return tracks


def select_tracks(study, which):
    with (study / "splits/v1/lrlpr.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if which == "diagnostic":
        tracks = [row for row in rows if row["prior_diagnostic"] == "True"]
    elif which == "holdout":
        tracks = frozen_holdout(study, rows)
    else:
        raise ValueError(f"Unknown calibration cohort: {which}")
    counts = Counter(row["scenario"] for row in tracks)
    if (counts != {"A": 256, "B": 256} or len({row["scene_relpath"] for row in tracks}) != len(tracks)
            or any(row["split"] != "train" for row in tracks)):
        raise ValueError(f"Expected 256 distinct training tracks per scenario in {which}")
    return tracks


def prepare(dataset, study, profiles_path, source, which, destination):
    profiles = load_profiles(profiles_path)
    tracks = select_tracks(study, which)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        output = Path(temporary) / "inputs"
        output.mkdir()
        with (output / "frames.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scenario", "scene", "plate_text", "source", "frame"])
            for row in tracks:
                scenario, rel, label = row["scenario"], row["scene_relpath"], row["plate_text"]
                folder = dataset / rel
                (hr_path,) = folder.glob("hr-003.*")
                real = sorted(folder.glob("lr-*.*"))
                if [p.stem for p in real] != [f"lr-{i:03}" for i in range(1, 6)]:
                    raise ValueError(f"Expected five real LR frames in {rel}")
                for path in real:
                    writer.writerow([scenario, rel, label, "real", os.path.relpath(path.resolve(), destination.resolve())])
                lr3 = read_rgb(real[2])
                burst = synthesize_burst(read_rgb(hr_path), (lr3.shape[1], lr3.shape[0]), profiles[scenario],
                                         seed=123 + int(folder.name.removeprefix("track_")))
                subdir = Path(scenario) / folder.name / source
                (output / subdir).mkdir(parents=True)
                for i, frame in enumerate(burst, 1):
                    path = subdir / f"lr-{i:03}.png"
                    if not cv2.imwrite(str(output / path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Failed to write synthetic frame {path}")
                    writer.writerow([scenario, rel, label, source, path.as_posix()])
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Name of the synthetic source in the manifest")
    parser.add_argument("--tracks", choices=("diagnostic", "holdout"), required=True)
    parser.add_argument("--seed", type=int, choices=(46,), help="Original holdout seed (the track list is frozen)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.study, args.profiles, args.source, args.tracks, args.output)
