"""Generate one nine-frame v5 burst per eligible Ukrainian training plate."""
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
from PIL import Image

from task_driven_sr.synthesis import load_profiles, synthesize_burst


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def export(dataset, study, destination, pilot=None):
    if destination.exists():
        raise FileExistsError(destination)
    ukr_manifest = dataset / "restore_manifest.csv"
    split = study / "splits/v1/lrlpr.csv"
    lrlpr = study / "synth/v5"
    widths_manifest = lrlpr / "manifest.jsonl"
    reserved = {r["plate_text"] for r in csv_rows(split) if r["split"] != "train"}
    ukr = csv_rows(ukr_manifest)
    reserved.update(r["label"] for r in ukr if r["split"] != "train")
    train = sorted((r for r in ukr if r["split"] == "train" and r["status"] == "ok"
                    and r["label"] not in reserved), key=lambda r: r["relpath"])
    widths = {"A": [], "B": []}
    with widths_manifest.open() as stream:
        for r in map(json.loads, stream):
            if r["split"] == "train":
                widths[r["scenario"]].append(r["target_lr_size"][0])
    for values in widths.values():
        values.sort()
    if not train or not all(widths.values()):
        raise ValueError("Expected Ukrainian training plates and training LR widths for both profiles")
    pilot_rows = {(r["source_relpath"], r["profile"]): r for r in csv_rows(pilot)} if pilot else {}
    rng = np.random.default_rng(42)
    half = len(train) // 2
    assignments = rng.permutation(["A"] * half + ["B"] * (len(train) - half))
    frame_names = [f"lr-{i:03}.png" for i in range(1, 10)]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".ukr-export-") as temp:
        output = Path(temp) / "export"
        output.mkdir()
        copyfile(lrlpr / "generation.yaml", output / "generation.yaml")
        copyfile(dataset / "data.yaml", output / "source-data.yaml")
        profiles = load_profiles(output / "generation.yaml")
        with (output / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for i, (row, scenario) in enumerate(zip(train, assignments, strict=True), 1):
                profile = f"v5-{scenario}"
                source_rel = Path(row["relpath"])
                if source_rel.parts != ("train", "images", source_rel.name):
                    raise ValueError(f"Unexpected UKR training path: {source_rel}")
                source = dataset / source_rel
                boxes = source.parent.parent / "labels" / source.with_suffix(".txt").name
                with Image.open(source) as image:
                    hr = np.asarray(image.convert("RGB"))
                rank = float(rng.random())
                seed = int(rng.integers(0, 2**31))
                preview = pilot_rows.get((row["relpath"], profile))
                if preview:
                    rank, seed = float(preview["width_quantile"]), int(preview["burst_seed"])
                distribution = widths[scenario]
                w = distribution[int(rank * len(distribution))]
                h = round(w * hr.shape[0] / hr.shape[1])
                if preview and (int(preview["width_lr"]), int(preview["height_lr"])) != (w, h):
                    raise ValueError(f"Pilot dimensions disagree for {source_rel} and {profile}")
                frames = synthesize_burst(hr, (w, h), profiles[scenario], seed=seed)
                rel = Path("train") / source.stem
                folder = output / rel
                folder.mkdir(parents=True)
                copyfile(source, folder / "hr.png")
                copyfile(boxes, folder / "boxes.txt")
                for name, frame in zip(frame_names, frames, strict=True):
                    Image.fromarray(frame).save(folder / name)
                record = dict(scene_relpath=rel.as_posix(), source_relpath=source_rel.as_posix(),
                              split="train", label=row["label"], profile=profile, width_quantile=rank,
                              sample_seed=seed, target_lr_size=[w, h], source_hr_name="hr.png",
                              source_annotation_name="boxes.txt", frame_names=frame_names,
                              reference_frame_name=frame_names[4])
                manifest.write(json.dumps(record) + "\n")
                if i % 2000 == 0 or i == len(train):
                    print(f"{i}/{len(train)} scenes", flush=True)
        inputs = [ukr_manifest, split, widths_manifest, output / "generation.yaml"]
        if pilot:
            inputs.append(pilot)
        summary = dict(scenes_by_profile={f"v5-{s}": n for s, n in Counter(assignments).items()},
                       frames=9 * len(train), assignment_seed=42, opencv_version=cv2.__version__,
                       numpy_version=np.__version__, input_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                                                                  for p in inputs})
        (output / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Ukrainian HR dataset")
    parser.add_argument("--study", type=Path, required=True, help="RESTORE_LRLPR26 root with split v1 and synth/v5")
    parser.add_argument("--pilot", type=Path, help="Reuse widths and burst seeds for previewed plates")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.dataset, args.study, args.output, args.pilot)
