from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from srforge.metrics import Metric

from task_driven_sr.training.parseq import CharsetAdapter, FrozenPARSeq, FULL_CHARSET, Tokenizer


class MaskedSobelLoss(Metric):
    def __init__(self, squared: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.squared = squared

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
        difference = sr_edges - hr_edges
        error = difference.square() if self.squared else difference.abs()
        if mask is not None:
            # The valid mask is the same for every channel; wrappers may pass it per RGB channel.
            edge_mask = mask[:, :1].expand(-1, error.shape[1], -1, -1)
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


class CharacterWeightedL1(Metric):
    best_min = True

    def __init__(self, boost: float = 3.0, **kwargs):
        super().__init__(**kwargs)
        self.boost = boost

    def calculate_score(self, sr: torch.Tensor, hr: torch.Tensor, mask: torch.Tensor, char_mask: torch.Tensor):
        weights = (mask * (1 + (self.boost - 1) * char_mask)).expand_as(sr)
        return ((sr - hr).abs() * weights).sum((1, 2, 3)) / weights.sum((1, 2, 3)).clamp_min(1)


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


class AutoregressivePARSeqLoss(Metric):
    best_min = True

    def __init__(self, weights_path: str, device: str, **kwargs):
        super().__init__(**kwargs)
        with torch.random.fork_rng(devices=[]):
            self.teacher = FrozenPARSeq(weights_path, decode_ar=True).to(device)

    def calculate_score(self, sr: torch.Tensor, label: Sequence[str] | str) -> torch.Tensor:
        return self.teacher.plate_cross_entropy(sr, [label] if isinstance(label, str) else label)


__all__ = ["AutoregressivePARSeqLoss", "CharacterWeightedL1", "MaskedSobelLoss",
           "PARSeqCrossEntropyLoss", "SRLRConsistencyLoss"]
