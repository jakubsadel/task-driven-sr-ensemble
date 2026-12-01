"""Frozen, single-image FastPlate validation for the article experiments."""
from pathlib import Path
from typing import Sequence

from PIL import Image
import torch
from srforge.metrics import Metric

from task_driven_sr.inference.ocr.fastplate_onnx import FastPlateONNXPredictor, decode_plate
from task_driven_sr.inference.utils.french_lp_format import challenge_score_proxy
from task_driven_sr.training.study_metrics import scenario_parts


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        updated = [i]
        for j, right in enumerate(b, 1):
            updated.append(min(row[j] + 1, updated[-1] + 1, row[j - 1] + (left != right)))
        row = updated
    return row[-1]


class PlateOCR(Metric):
    """FastPlate reading of SR. Exact match and edits use the plain reading. The XLPSR challenge
    score abstains, as the challenge submission did, on characters below ``min_confidence``:
    +2 per correct character at its position, -1 per wrong or surplus one, 0 for an abstention."""
    best_min = False
    differentiable = False

    def __init__(self, model_dir: str, min_confidence: float = 0.25, **kwargs):
        super().__init__(**kwargs)
        self.min_confidence = float(min_confidence)
        folder = Path(model_dir)
        self.ocr = FastPlateONNXPredictor(
            folder / "cct_s_v2_global.onnx", folder / "cct_s_v2_global_plate_config.yaml",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    def calculate_score(self, sr: torch.Tensor, label: Sequence[str]):
        images = sr.detach().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        probs = self.ocr.predict_probabilities([Image.fromarray(image) for image in images])
        cfg = self.ocr.config
        decoded = [decode_plate(p, cfg.alphabet, cfg.pad_char) for p in probs]
        preds = [text for text, _ in decoded]
        abstained = ["".join(c if conf >= self.min_confidence else "_" for c, conf in zip(text, confs))
                     for text, confs in decoded]
        pairs = list(zip(preds, label, strict=True))
        return {
            "exact": sr.new_tensor([pred == gt for pred, gt in pairs]),
            "edits": sr.new_tensor([edit_distance(pred, gt) for pred, gt in pairs]),
            "chars": sr.new_tensor([len(gt) for gt in label]),
            "challenge": sr.new_tensor([challenge_score_proxy(gt, pred) for pred, gt in zip(abstained, label)]),
            "challenge_max": sr.new_tensor([2 * len(gt) for gt in label]),
        }


class ScenarioPlateOCR(PlateOCR):
    """Score each SR once and accumulate separate counts for real A and B."""

    def calculate_score(self, sr: torch.Tensor, label: Sequence[str], scenario: Sequence[str]):
        reads = super().calculate_score(sr, label)
        return scenario_parts(reads, scenario)


def scenario_plate_metrics(parts):
    """Compute exact match per scene and corpus CER from accumulated OCR counts."""
    sums = {key: values.double().sum().item() for key, values in parts.items()}
    a, b = sums["A_scenes"], sums["B_scenes"]
    if min(a, b, sums["A_chars"], sums["B_chars"]) <= 0:
        raise ValueError("Both validation scenarios need labeled plates")
    metrics = {}
    for group in ("A", "B"):
        metrics[f"plate_exact_match_{group}"] = sums[f"{group}_exact"] / sums[f"{group}_scenes"]
        metrics[f"cer_{group}"] = sums[f"{group}_edits"] / sums[f"{group}_chars"]
    # Divide once so an equal macro score ties even when the hits move between A and B.
    metrics["plate_exact_match"] = (sums["A_exact"] * b + sums["B_exact"] * a) / (2 * a * b)
    metrics["cer"] = (sums["A_edits"] + sums["B_edits"]) / (sums["A_chars"] + sums["B_chars"])
    if "A_challenge" in sums:
        # XLPSR challenge score normalized by its maximum, 2 points per ground-truth character.
        for group in ("A", "B"):
            metrics[f"challenge_score_{group}"] = sums[f"{group}_challenge"] / sums[f"{group}_challenge_max"]
        metrics["challenge_score"] = ((sums["A_challenge"] + sums["B_challenge"])
                                      / (sums["A_challenge_max"] + sums["B_challenge_max"]))
    return metrics
