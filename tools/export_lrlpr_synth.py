"""Export nine synthetic LR frames and the source HR3 for each LRLPR training track."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from task_driven_sr.synthesis import load_profiles, synthesize_burst


def export(dataset, split, profiles_path, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with split.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    train = [row for row in rows if row["split"] == "train"]
    reserved = {row["plate_text"] for row in rows if row["split"] != "train"}
    if not train or reserved.intersection(row["plate_text"] for row in train):
        raise ValueError("Expected a nonempty training split disjoint from reserved plates")

    frame_names = [f"lr-{i:03}.png" for i in range(1, 10)]
    counts = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".lrlpr-export-") as temp:
        output = Path(temp) / "export"
        output.mkdir()
        copyfile(profiles_path, output / "generation.yaml")
        profiles = load_profiles(output / "generation.yaml")
        with (output / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for i, row in enumerate(train, 1):
                rel = Path(row["scene_relpath"])
                scenario, label = row["scenario"], row["plate_text"]
                if rel.parts != ("train", f"Scenario-{scenario}", row["layout"], rel.name):
                    raise ValueError(f"Unexpected LRLPR training path: {rel}")
                source = dataset / rel
                annotation = json.loads((source / "annotations.json").read_bytes())
                if not label or annotation["plate_text"].strip() != label:
                    raise ValueError(f"Plate label mismatch in {rel}")
                hr_path, = source.glob("hr-003.*")
                lr_path, = source.glob("lr-003.*")
                hr = cv2.imread(str(hr_path), cv2.IMREAD_COLOR)
                lr = cv2.imread(str(lr_path), cv2.IMREAD_COLOR)
                if hr is None or lr is None:
                    raise OSError(f"Could not decode HR3 or LR3 in {rel}")
                lr_size = (lr.shape[1], lr.shape[0])
                seed = 123 + int(rel.name.removeprefix("track_"))
                frames = synthesize_burst(cv2.cvtColor(hr, cv2.COLOR_BGR2RGB), lr_size,
                                          profiles[scenario], seed=seed)
                folder = output / rel
                folder.mkdir(parents=True)
                copyfile(hr_path, folder / hr_path.name)
                for name, frame in zip(frame_names, frames, strict=True):
                    if not cv2.imwrite(str(folder / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Failed to write {rel / name}")
                record = dict(scene_relpath=rel.as_posix(), scenario=scenario, layout=row["layout"],
                              label=label, split="train", source_hr_name=hr_path.name, sample_seed=seed,
                              target_lr_size=lr_size, frame_names=frame_names, reference_frame_name=frame_names[4])
                manifest.write(json.dumps(record) + "\n")
                counts[scenario] += 1
                if i % 2000 == 0 or i == len(train):
                    print(f"{i}/{len(train)} tracks", flush=True)
        summary = dict(scenes_by_scenario=dict(counts), frames=len(train) * len(frame_names),
                       split_sha256=sha256(split.read_bytes()).hexdigest(),
                       profile_sha256=sha256((output / "generation.yaml").read_bytes()).hexdigest(),
                       opencv_version=cv2.__version__, numpy_version=np.__version__)
        (output / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.dataset, args.split, args.profiles, args.output)
