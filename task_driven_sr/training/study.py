"""Budget and sample order for the 21 RESTORE training runs."""
from collections.abc import Iterator
from fractions import Fraction

import numpy as np
from torch.utils.data import Sampler


def set_study_budget(cfg):
    batch = cfg.training.batch_size
    effective = cfg.study.effective_batch
    steps = cfg.training.updates_per_epoch
    if min(batch, effective, steps, cfg.training.epochs) < 1 or effective % batch:
        raise ValueError("Use positive training budgets and a microbatch dividing the effective batch")
    cfg.training_runner.params.gradient_accumulation_steps = effective // batch
    if cfg.variant.match_pretrain_updates:
        extra = cfg.study.pretrain_epochs * cfg.study.pretrain_updates_per_epoch
        epochs, remainder = divmod(extra, steps)
        if remainder:
            raise ValueError("The control extension must cover the exact stage-1 update budget")
        cfg.checkpoint_hook.params.primary_epochs = cfg.training.epochs
        cfg.training.epochs += epochs


class StudySampler(Sampler[int]):
    """Exact per-source quotas, shuffled with the same epoch seed for every model."""

    def __init__(self, dataset, draws: int, seed: int):
        self.lengths = getattr(dataset, "source_lengths", [len(dataset)])
        weights = [Fraction(str(value)) for value in getattr(dataset, "source_weights", [1])]
        if draws < 1 or len(weights) != len(self.lengths) or min(self.lengths) < 1 or min(weights) <= 0:
            raise ValueError("Supply positive draws and one positive weight per nonempty source")
        total = sum(weights)
        quotas = [draws * weight / total for weight in weights]
        if any(quota.denominator != 1 for quota in quotas):
            raise ValueError("Each source needs an integer quota per epoch")
        self.quotas = [int(quota) for quota in quotas]
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return sum(self.quotas)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng([self.seed, self.epoch])
        indices = []
        offset = 0
        for size, quota in zip(self.lengths, self.quotas, strict=True):
            while quota:
                count = min(size, quota)
                indices.extend(offset + rng.permutation(size)[:count])
                quota -= count
            offset += size
        rng.shuffle(indices)
        return map(int, indices)
