"""Compare image statistics of real and synthetic LR frames listed in a calibration manifest.

The middle frame of each scene/source (real LR3, synthetic LR5) gives brightness, contrast,
gradient energy and Laplacian variance on the native crop, with the definitions of the
challenge scene profiler. Inter-frame variation is the mean absolute luminance difference
between every other frame and the middle one on the network's 72 x 32 canvas.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np

from task_driven_sr.inference.data.xlpsr_burst import fit_array_to_xlpsr_canvas, load_rgb_array

STATS = ("brightness", "contrast", "gradient_energy", "laplacian_variance", "frame_variation")


def luminance(image):
    x = image.astype(np.float32) / 255.0
    return 0.2989 * x[..., 0] + 0.5870 * x[..., 1] + 0.1140 * x[..., 2]


def single_frame(image):
    gray = luminance(image)
    gy, gx = np.gradient(gray)
    span = float(gray.max() - gray.min())
    normalized = (gray - gray.min()) / span if span > 1e-6 else gray - gray.min()
    return dict(brightness=float(gray.mean()), contrast=float(gray.std()),
                gradient_energy=float((gx**2 + gy**2).mean()),
                laplacian_variance=float(cv2.Laplacian(normalized, cv2.CV_32F).var()))


def frame_variation(frames):
    canvas = [luminance(fit_array_to_xlpsr_canvas(f)) for f in frames]
    middle = len(canvas) // 2
    return float(np.mean([np.abs(c - canvas[middle]).mean() for i, c in enumerate(canvas) if i != middle]))


def analyse(manifest, output):
    if output.exists():
        raise FileExistsError(output)
    groups = defaultdict(list)
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["scenario"], row["scene"], row["source"]].append(manifest.parent / row["frame"])
    per_scene = []
    for (scenario, scene, source), paths in sorted(groups.items()):
        frames = [load_rgb_array(p) for p in sorted(paths)]
        per_scene.append(dict(scenario=scenario, scene=scene, source=source,
                              **single_frame(frames[len(frames) // 2]), frame_variation=frame_variation(frames)))
    output.mkdir(parents=True)
    with (output / "per_scene_stats.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_scene[0]))
        writer.writeheader()
        writer.writerows(per_scene)
    summary = []
    for scenario in sorted({r["scenario"] for r in per_scene}):
        rows = [r for r in per_scene if r["scenario"] == scenario]
        real = {k: np.median([r[k] for r in rows if r["source"] == "real"]) for k in STATS}
        for source in dict.fromkeys(r["source"] for r in rows):
            values = {k: np.array([r[k] for r in rows if r["source"] == source]) for k in STATS}
            entry = dict(scenario=scenario, source=source, scenes=len(values[STATS[0]]))
            for k in STATS:
                entry[f"{k}_median"] = float(np.median(values[k]))
                entry[f"{k}_ratio_to_real"] = float(np.median(values[k]) / real[k])
            entry["frame_variation_p10"], entry["frame_variation_p90"] = map(
                float, np.quantile(values["frame_variation"], [0.1, 0.9]))
            summary.append(entry)
    with (output / "summary_stats.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    analyse(args.manifest, args.output)
