"""Learning-rate schedules of the RESTORE study, stepped once per epoch by SR-Forge."""
from torch.optim.lr_scheduler import LRScheduler


class StableDecayLR(LRScheduler):
    """Constant LR for ``stable_epochs`` epochs, then linear decay to ``final_lr`` at the last epoch.

    The first epoch after the stable phase still trains at the initial LR; the decay reaches
    ``final_lr`` in epoch ``total_epochs``. With 80 of 100 epochs this is LinearLR from 1e-4 at
    epoch 81 to 1e-6 at epoch 100, the cooldown tested on RAMS (W&B c3ljq9h6).

    The checkpoint keeps only the step count, never the phase lengths: a resumed run follows its
    config, and a run branched from the end of the stable phase can lengthen it.
    """

    _config = ("stable_epochs", "total_epochs", "final_lr")

    def __init__(self, optimizer, stable_epochs: int, total_epochs: int, final_lr: float = 1e-6,
                 last_epoch: int = -1):
        if not 0 <= stable_epochs <= total_epochs - 2:
            raise ValueError(f"Need at least two decay epochs after {stable_epochs} of {total_epochs}")
        self.stable_epochs, self.total_epochs, self.final_lr = int(stable_epochs), int(total_epochs), float(final_lr)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # last_epoch is the 0-based index of the epoch about to train.
        span = self.total_epochs - 1 - self.stable_epochs
        progress = min(max(self.last_epoch - self.stable_epochs, 0) / span, 1.0)
        return [base + (self.final_lr - base) * progress for base in self.base_lrs]

    def state_dict(self):
        return {key: value for key, value in super().state_dict().items() if key not in self._config}
