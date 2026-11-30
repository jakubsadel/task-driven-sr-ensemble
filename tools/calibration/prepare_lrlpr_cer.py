"""Generate the paired real/v1/v2/v3 OCR manifest for the frozen LRLPR diagnostic tracks."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import yaml

from profile_v3 import generate
from xlpsr_challenge.n_RCD import PlateBurstSynthesizer, UFPRSyntheticBurstConfig


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def prepare(dataset, study, base_config, destination):
    with (study / "splits/v1/lrlpr.csv").open(newline="") as stream:
        scenes = [r for r in csv.DictReader(stream) if r["prior_diagnostic"] == "True"]
    if (Counter(r["scenario"] for r in scenes) != {"A": 256, "B": 256}
            or len({r["scene_relpath"] for r in scenes}) != 512 or any(r["split"] != "train" for r in scenes)):
        raise ValueError("Expected 256 distinct training tracks per scenario in the diagnostic manifest")

    base = yaml.safe_load(base_config.read_bytes())
    configs = {}
    for sc in ("A", "B"):
        for version in ("v1", "v2"):
            path = study / "pilot" / version / "profiles" / f"{sc}.yaml"
            configs[sc, version] = UFPRSyntheticBurstConfig.from_dict({**base, **yaml.safe_load(path.read_bytes())})

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        output = Path(temporary) / "inputs"
        output.mkdir()
        with (output / "frames.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scenario", "scene", "plate_text", "source", "frame"])
            for row in scenes:
                sc, rel, label = row["scenario"], row["scene_relpath"], row["plate_text"]
                folder = dataset / rel
                if json.loads((folder / "annotations.json").read_bytes())["plate_text"].strip() != label or not label:
                    raise ValueError(f"Label mismatch in {rel}")
                (hr_path,) = folder.glob("hr-003.*")
                real_paths = sorted(folder.glob("lr-*.*"))
                if [p.stem for p in real_paths] != [f"lr-{i:03}" for i in range(1, 6)]:
                    raise ValueError(f"Expected the five real LR frames in {rel}")
                for path in real_paths:
                    writer.writerow([sc, rel, label, "real", os.path.relpath(path.resolve(), destination.resolve())])
                hr, lr3 = read_rgb(hr_path), read_rgb(real_paths[2])
                args = dict(label=label, source_scene_relpath=rel, split="train", source_hr_name=hr_path.name,
                            sample_seed=123 + int(folder.name.removeprefix("track_")))
                original = PlateBurstSynthesizer(configs[sc, "v1"]).generate_burst_from_hr(
                    hr, target_lr_size=lr3.shape[1::-1], **args)
                v1 = [np.rint(frame * 255).astype(np.uint8) for frame in original.burst_images]
                v3, _, _, v2 = generate(configs[sc, "v2"], sc, hr, lr3, **args)
                for version, burst in (("v1", v1), ("v2", v2), ("v3", v3)):
                    if len(burst) != 9:
                        raise ValueError(f"Expected nine {version} frames in {rel}")
                    subdir = Path(sc) / folder.name / version
                    (output / subdir).mkdir(parents=True)
                    for i, frame in enumerate(burst, 1):
                        if frame.shape != lr3.shape or frame.dtype != np.uint8:
                            raise ValueError(f"Unexpected {version} image dimensions or dtype in {rel}")
                        path = subdir / f"lr-{i:03}.png"
                        Image.fromarray(frame).save(output / path)
                        writer.writerow([sc, rel, label, version, path.as_posix()])
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.study, args.base_config, args.output)
