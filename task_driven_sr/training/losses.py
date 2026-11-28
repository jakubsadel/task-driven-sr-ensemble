from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from srforge.metrics import Metric

from task_driven_sr.training.parseq import CharsetAdapter, FULL_CHARSET, Tokenizer


class MaskedSobelLoss(Metric):
    @property
    def best_min(self) -> bool:
        return True

    def calculate_score(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kernel_x = sr.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        kernel_y = kernel_x.t()
        channels = sr.shape[1]
        kernel_x = kernel_x.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        kernel_y = kernel_y.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        sr_edges = torch.cat([
            F.conv2d(sr, kernel_x, padding=1, groups=channels),
            F.conv2d(sr, kernel_y, padding=1, groups=channels),
        ], dim=1)
        hr_edges = torch.cat([
            F.conv2d(hr, kernel_x, padding=1, groups=channels),
            F.conv2d(hr, kernel_y, padding=1, groups=channels),
        ], dim=1)
        error = (sr_edges - hr_edges).abs()
        if mask is not None:
            edge_mask = mask.repeat(1, error.shape[1], 1, 1)
            return (error * edge_mask).sum((1, 2, 3)) / edge_mask.sum((1, 2, 3)).clamp_min(1)
        return error.mean((1, 2, 3))


class SRLRConsistencyLoss(Metric):
    @property
    def best_min(self) -> bool:
        return True

    def calculate_score(
        self,
        sr: torch.Tensor,
        lr_ref: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        downsampled = F.interpolate(sr, size=lr_ref.shape[-2:], mode="area")
        error = (downsampled - lr_ref).abs()
        if mask is not None:
            mask = F.interpolate(mask.float(), size=lr_ref.shape[-2:], mode="nearest")
            mask = mask.repeat(1, error.shape[1], 1, 1)
            return (error * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)
        return error.mean((1, 2, 3))


class PARSeqCrossEntropyLoss(Metric):
    def __init__(self, *, charset: str = FULL_CHARSET, **kwargs) -> None:
        super().__init__(**kwargs)
        self.tokenizer = Tokenizer(charset)
        self.adapter = CharsetAdapter(charset)

    @property
    def best_min(self) -> bool:
        return True

    def calculate_score(self, logits: torch.Tensor, label: Sequence[str] | str) -> torch.Tensor:
        labels = [label] if isinstance(label, str) else list(label)
        labels = [self.adapter(str(item).strip()) for item in labels]
        targets = self.tokenizer.encode(labels, logits.device)[:, 1:]
        steps = min(logits.shape[1], targets.shape[1])
        targets = targets[:, :steps]
        logits = logits[:, :steps]
        valid = targets != self.tokenizer.pad_id
        per_token = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=self.tokenizer.pad_id)
        counts = valid.sum(1)
        result = (per_token * valid).sum(1) / counts.clamp_min(1)
        return torch.where(counts > 0, result, torch.zeros_like(result))


__all__ = ["MaskedSobelLoss", "PARSeqCrossEntropyLoss", "SRLRConsistencyLoss"]
