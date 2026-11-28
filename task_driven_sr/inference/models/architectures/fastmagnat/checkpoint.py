"""Shared activation checkpoint policy for full-size burst adapters."""
import torch
from torch.utils.checkpoint import checkpoint


class ActivationCheckpointMixin:
    def _checkpoint(self, function, *args):
        if self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)
