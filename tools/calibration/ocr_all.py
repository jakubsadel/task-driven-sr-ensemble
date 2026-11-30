"""Score all frames in a CSV manifest with four FastPlate models, then average CER per scene/source."""
import argparse
from collections import defaultdict
import csv
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from tqdm import tqdm

from task_driven_sr.inference.data.xlpsr_burst import fit_array_to_xlpsr_canvas, load_rgb_array
from task_driven_sr.inference.ocr.fastplate_onnx import (
    EXPECTED_FASTPLATE_MODELS, FastPlateONNXPredictor, decode_plate, resolve_onnx_providers,
)
from task_driven_sr.training.study_ocr import edit_distance


def score(manifest: Path, models: Path, output: Path, device: str, batch_size: int):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if output.exists():
        raise FileExistsError(output)
    with manifest.open(newline="") as handle:
        frames = list(csv.DictReader(handle))
    if not frames:
        raise ValueError("Empty frame manifest")
    labels = {}
    frame_ids = set()
    for row in frames:
        scene = (row["scenario"], row["scene"])
        label = row["plate_text"]
        if not label or labels.setdefault(scene, label) != label:
            raise ValueError(f"Missing or inconsistent label for {scene}")
        frame_id = (*scene, row["source"], row["frame"])
        if frame_id in frame_ids:
            raise ValueError(f"Duplicate frame: {frame_id}")
        frame_ids.add(frame_id)

    predictors = []
    for model_id, onnx, config in EXPECTED_FASTPLATE_MODELS:
        predictor = FastPlateONNXPredictor(models / model_id / onnx, models / model_id / config,
                                           resolve_onnx_providers(device))
        print(f"{model_id}: {predictor.session.get_providers()}", flush=True)
        predictors.append((model_id, predictor))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        result = Path(temporary) / "scores"
        result.mkdir()
        totals = defaultdict(lambda: [0, 0, 0])  # reads, edits, exact matches
        with (result / "per_frame.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scenario", "scene", "plate_text", "source", "frame", "model", "prediction", "edits"])
            for batch in tqdm(batched(frames, batch_size), total=(len(frames)+batch_size-1)//batch_size,
                              desc="FastPlate batches", mininterval=8):
                images = [Image.fromarray(fit_array_to_xlpsr_canvas(load_rgb_array(manifest.parent / r["frame"])))
                          for r in batch]
                for model_id, predictor in predictors:
                    cfg = predictor.config
                    for row, probs in zip(batch, predictor.predict_probabilities(images), strict=True):
                        pred, _ = decode_plate(probs, cfg.alphabet, cfg.pad_char)
                        label = row["plate_text"]
                        edits = edit_distance(pred, label)
                        counts = totals[row["scenario"], row["scene"], row["source"]]
                        counts[0] += 1
                        counts[1] += edits
                        counts[2] += int(pred == label)
                        writer.writerow([row["scenario"], row["scene"], label, row["source"], row["frame"],
                                         model_id, pred, edits])
        with (result / "per_scene.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scenario", "scene", "plate_text", "source", "frames", "reads", "cer", "exact"])
            for (sc, scene, source), (reads, edits, exact) in sorted(totals.items()):
                label = labels[sc, scene]
                writer.writerow([sc, scene, label, source, reads // len(predictors), reads,
                                 edits / (reads * len(label)), exact / reads])
        result.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="One row per frame; paths relative to manifest")
    parser.add_argument("--models", type=Path, default=Path("checkpoints/fastplate"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    score(args.manifest, args.models, args.output, args.device, args.batch_size)
