"""Pick the most legible of the five HR frames of each real LRLPR training track.

The xlpsr challenge trained on the HR frame that OCR read as the ground-truth text, not on
a fixed frame. Here FastPlate CCT-S v2 reads hr-001 to hr-005 of every training track on the
64 x 144 canvas that validation also uses. The frame read exactly with the highest mean
confidence wins. Without an exact reading, the lowest edit distance wins, then the
confidence. HR3, the frame nearest the LR3 reference, stays whenever it is read exactly; another
frame replaces it only when it is not. Validation keeps HR3, so validation metrics stay
comparable across recipes.

    python -m task_driven_sr.training.lrlpr_hr_selection --output ~/datasets/RESTORE_LRLPR26/hr_selection/v1
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import _fit, _read_rgb
from .study_data import LRLPR_SUFFIX
from .study_ocr import edit_distance

HR_SIZE = (64, 144)


class _Frames(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = Path(root), rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        suffix = LRLPR_SUFFIX[row["scenario"]]
        folder = self.root / row["scene_relpath"]
        images = [_fit(_read_rgb(folder / f"hr-{i:03d}{suffix}"), HR_SIZE) for i in range(1, 6)]
        return index, np.stack(images)


def choose(readings, label):
    """readings: [(name, text, confidence)] -> (name, rule, edit distance, confidence)."""
    scored = [(edit_distance(text, label), name != readings[2][0], -confidence, name, confidence)
              for name, text, confidence in readings]
    distance, _, _, name, confidence = min(scored)
    return name, "exact" if distance == 0 else "nearest", distance, confidence


def main(argv=None) -> int:
    from .study_ocr import FastPlateONNXPredictor, decode_plate

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lrlpr", type=Path, default=Path("~/datasets/LRLPR-26").expanduser())
    parser.add_argument("--split", type=Path, default=Path("~/datasets/RESTORE_LRLPR26/splits/v1/lrlpr.csv").expanduser())
    parser.add_argument("--fastplate", type=Path, default=Path("checkpoints/fastplate/cct-s-v2-global-model"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    with args.split.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    ocr = FastPlateONNXPredictor(args.fastplate / "cct_s_v2_global.onnx",
                                 args.fastplate / "cct_s_v2_global_plate_config.yaml",
                                 providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / "legible_hr.csv"
    fields = ["scene_relpath", "scenario", "plate_text", "hr_name", "rule", "edit_distance", "confidence",
              "hr3_exact", "readings"]
    counts = {"exact": 0, "nearest": 0, "changed": 0, "hr3_exact": 0}
    with out.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, images in DataLoader(_Frames(args.lrlpr, rows), batch_size=None, num_workers=6):
            row = rows[index]
            suffix = LRLPR_SUFFIX[row["scenario"]]
            probs = ocr.predict_probabilities([Image.fromarray(image) for image in images.numpy()])
            readings = []
            for i, p in enumerate(probs, 1):
                text, confidences = decode_plate(p, ocr.config.alphabet, ocr.config.pad_char)
                readings.append((f"hr-{i:03d}{suffix}", text, float(np.mean(confidences)) if confidences else 0.0))
            label = row["plate_text"].strip().upper()
            name, rule, distance, confidence = choose(readings, label)
            hr3_exact = readings[2][1] == label
            counts[rule] += 1
            counts["changed"] += name != readings[2][0]
            counts["hr3_exact"] += hr3_exact
            writer.writerow(dict(scene_relpath=row["scene_relpath"], scenario=row["scenario"], plate_text=label,
                                 hr_name=name, rule=rule, edit_distance=distance, confidence=f"{confidence:.4f}",
                                 hr3_exact=int(hr3_exact),
                                 readings=";".join(f"{n}:{t}:{c:.3f}" for n, t, c in readings)))
    out.with_suffix(".tmp").replace(out)
    print(out, {k: f"{v} ({100 * v / len(rows):.1f}%)" for k, v in counts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
