"""Full-reference validation on the common RGB plate canvas."""
from collections.abc import Sequence

import torch
from srforge.metrics import Metric
from srforge.metrics.image import LPIPS, SSIM
from srforge.metrics.regression import PSNR


def scenario_parts(scores, scenario):
    first = next(iter(scores.values()))
    if len(scenario) != len(first) or set(scenario) - {"A", "B"}:
        raise ValueError("Expected one A or B scenario for every validation plate")
    parts = {}
    for group in ("A", "B"):
        member = first.new_tensor([value == group for value in scenario])
        parts[f"{group}_scenes"] = member
        for name, values in scores.items():
            parts[f"{group}_{name}"] = member * values
    return parts


class PlateImageQuality(Metric):
    """Per-scene RGB scores, with neutral padding and a common valid HR mask."""
    differentiable = False
    best_min = False

    def __init__(self, device, **kwargs):
        super().__init__(**kwargs)
        self.psnr = PSNR(data_range=1.0)
        self.ssim = SSIM(window_size=11)
        self.lpips = LPIPS(net="alex", device=device).eval().requires_grad_(False)

    @torch.no_grad()
    def calculate_score(self, sr: torch.Tensor, hr: torch.Tensor, mask: torch.Tensor,
                        scenario: Sequence[str] | None = None):
        valid = mask.bool()
        sr = torch.where(valid, sr.float().clamp(0, 1), 0.5)
        hr = torch.where(valid, hr.float().clamp(0, 1), 0.5)
        scores = {
            "psnr": self.psnr.calculate_score(sr, hr, mask),
            "ssim": self.ssim.calculate_score(sr, hr, mask),
            "lpips": self.lpips.calculate_score(sr, hr, mask),
        }
        if scenario is not None:
            scores.update(scenario_parts(scores, scenario))
        return scores


def image_quality_metrics(parts):
    means = {key: values.double().mean().item() for key, values in parts.items()}
    summary = {name: means[name] for name in ("psnr", "ssim", "lpips")}
    if "A_scenes" in means:
        for group in ("A", "B"):
            share = means[f"{group}_scenes"]
            if share <= 0:
                raise ValueError(f"No validation plates in scenario {group}")
            for name in ("psnr", "ssim", "lpips"):
                summary[f"{name}_{group}"] = means[f"{group}_{name}"] / share
    return summary
