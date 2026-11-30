"""Paired validation of RAMS outputs on pre-aligned real LRLPR A/B bursts."""
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from task_driven_sr.inference.ocr.fastplate_onnx import (
    EXPECTED_FASTPLATE_MODELS, decode_plate, load_plate_config, preprocess_for_fastplate,
)
from .study_metrics import PlateImageQuality, image_quality_metrics, scenario_parts
from .study_ocr import edit_distance, scenario_plate_metrics


class _FrozenReader:
    def __init__(self, checkpoints, model_id):
        _, model_name, config_name = next(spec for spec in EXPECTED_FASTPLATE_MODELS if spec[0] == model_id)
        folder = checkpoints / "fastplate" / model_id
        self.config = load_plate_config(folder / config_name)
        # Keep both frozen readers off the SR device and bound their CPU thread pools.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(folder / model_name), options, providers=["CPUExecutionProvider"])
        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        if input_info.shape[-1] == 1:
            self.config = replace(self.config, image_color_mode="grayscale")
        outputs = [output.name for output in self.session.get_outputs()]
        self.output_name = "plate" if "plate" in outputs else outputs[0]

    def read(self, images):
        cfg = self.config
        batch = np.stack([preprocess_for_fastplate(image, cfg) for image in images])
        raw, = self.session.run([self.output_name], {self.input_name: batch})
        scores = raw.reshape(len(images), cfg.max_plate_slots, len(cfg.alphabet))
        return [decode_plate(slots, cfg.alphabet, cfg.pad_char)[0] for slots in scores]


def _summarize(rows):
    scenarios = [row["scenario"] for row in rows]
    quality = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64)
               for key in ("psnr", "ssim", "lpips")}
    metrics = image_quality_metrics({**quality, **scenario_parts(quality, scenarios)})
    for field, prefix in (("cct_s_v2_read", ""), ("mobilevit_read", "mobilevit_")):
        counts = {
            "exact": torch.tensor([row[field] == row["label"] for row in rows], dtype=torch.int64),
            "edits": torch.tensor([edit_distance(row[field], row["label"]) for row in rows]),
            "chars": torch.tensor([len(row["label"]) for row in rows]),
        }
        rates = scenario_plate_metrics(scenario_parts(counts, scenarios))
        metrics.update({prefix + key: value for key, value in rates.items()})
    return metrics


class PilotValidation:
    """Reuse one instance to enforce identical named scenes, scenarios and labels at every evaluation."""

    def __init__(self, checkpoints: Path, device: torch.device):
        self.device = device
        self.quality = PlateImageQuality(device=device)
        self.primary = _FrozenReader(checkpoints, "cct-s-v2-global-model")
        self.mobilevit = _FrozenReader(checkpoints, "european-plates-mobile-vit-v2-model")
        self._scenes = None

    @torch.inference_mode()
    def evaluate(self, model, batches, destination: Path) -> dict[str, float]:
        """Score pre-aligned bursts; write a CSV (or scenes.csv within a destination directory)."""
        rows = []
        scenes = {}
        training = model.training
        parameter = next(model.parameters(), None)
        dtype = parameter.dtype if parameter is not None else None
        model.eval()
        try:
            for batch in batches:
                sr = model(batch["lrs"].to(device=self.device, dtype=dtype))
                hr = batch["hr"].to(self.device)
                mask = batch["hr_valid_mask"].to(self.device)
                scores = self.quality.calculate_score(sr, hr, mask)
                pixels = sr.float().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                images = [Image.fromarray(image) for image in pixels]
                values = zip(batch["name"], batch["scenario"], batch["label"], self.primary.read(images),
                             self.mobilevit.read(images), scores["psnr"].tolist(), scores["ssim"].tolist(),
                             scores["lpips"].tolist(), strict=True)
                for name, scenario, label, primary, mobilevit, psnr, ssim, lpips in values:
                    if not name or name in scenes or not label or scenario not in ("A", "B"):
                        raise ValueError(f"Invalid or duplicate validation scene {name!r}")
                    scenes[name] = (scenario, label)
                    rows.append(dict(name=name, scenario=scenario, label=label, cct_s_v2_read=primary,
                                     mobilevit_read=mobilevit, psnr=psnr, ssim=ssim, lpips=lpips))
        finally:
            model.train(training)

        if self._scenes is not None and scenes != self._scenes:
            raise ValueError("Validation scene names, scenarios or reference labels changed between pilots")
        if {scenario for scenario, _ in scenes.values()} != {"A", "B"}:
            raise ValueError("Paired validation requires labeled scenes in both A and B")
        rows.sort(key=lambda row: row["name"])
        metrics = _summarize(rows)

        path = destination if destination.suffix.lower() == ".csv" else destination / "scenes.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            temp_path = Path(temporary) / path.name
            with temp_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp_path.replace(path)
        self._scenes = scenes
        return metrics
