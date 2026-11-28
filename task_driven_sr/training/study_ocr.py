"""Frozen, single-image FastPlate validation for the article experiments."""
from pathlib import Path
from typing import Sequence

from PIL import Image
import torch
from srforge.metrics import Metric

from task_driven_sr.inference.ocr.fastplate_onnx import FastPlateONNXPredictor, decode_plate


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        updated = [i]
        for j, right in enumerate(b, 1):
            updated.append(min(row[j] + 1, updated[-1] + 1, row[j - 1] + (left != right)))
        row = updated
    return row[-1]


class PlateOCR(Metric):
    best_min = False
    differentiable = False

    def __init__(self, model_dir: str, **kwargs):
        super().__init__(**kwargs)
        folder = Path(model_dir)
        self.ocr = FastPlateONNXPredictor(
            folder / "cct_s_v2_global.onnx", folder / "cct_s_v2_global_plate_config.yaml",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    def calculate_score(self, sr: torch.Tensor, label: Sequence[str]):
        images = sr.detach().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        probs = self.ocr.predict_probabilities([Image.fromarray(image) for image in images])
        cfg = self.ocr.config
        preds = [decode_plate(p, cfg.alphabet, cfg.pad_char)[0] for p in probs]
        pairs = list(zip(preds, label, strict=True))
        return {
            "exact": sr.new_tensor([pred == gt for pred, gt in pairs]),
            "edits": sr.new_tensor([edit_distance(pred, gt) for pred, gt in pairs]),
            "chars": sr.new_tensor([len(gt) for gt in label]),
        }
