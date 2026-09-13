from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from srforge.training.context import Context
from srforge.training.hooks import Hook, hooks_into
from srforge.utils.checkpoint import _restore_rng_states, load_checkpoint, save_checkpoint


class LocalCheckpointHook(Hook):
    """Write local metrics, resume state, and raw inference-compatible SR weights."""

    def __init__(self, output_dir: str, architecture: str, tracker=None) -> None:
        super().__init__()
        self.output_dir = Path(output_dir).expanduser()
        self.architecture = str(architecture).lower()
        self.tracker = tracker
        self.best_loss: float | None = None

    @hooks_into("on_training_began")
    def restore_best(self, ctx: Context) -> None:
        if ctx.best_losses is not None:
            value = ctx.best_losses.get("total")
            self.best_loss = None if value is None else float(value)

    @hooks_into("on_trainer_epoch_finished")
    def save(self, ctx: Context) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        train_metrics = self._plain_metrics(ctx.train_loss.as_summary_dict())
        val_metrics = self._plain_metrics(ctx.val_loss.as_summary_dict())
        value = float(ctx.val_loss.total_weighted().mean().detach().cpu())
        record = {"epoch": int(ctx.epoch), "train": train_metrics, "validation": val_metrics}
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if self.tracker is not None:
            flattened = {f"train/{key}": value for key, value in train_metrics.items()}
            flattened.update({f"validation/{key}": value for key, value in val_metrics.items()})
            self.tracker.log_metrics(flattened, step=int(ctx.epoch))
        suffixes = []
        if self.best_loss is None or value < self.best_loss:
            self.best_loss = value
            suffixes.append("best")
        suffixes.append("last")
        self._save(ctx, suffixes)

    @staticmethod
    def _plain_metrics(metrics: dict) -> dict:
        def plain(value):
            if torch.is_tensor(value):
                return float(value.detach().cpu())
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            return value

        return plain(metrics)

    def _save(self, ctx: Context, suffixes: list[str]) -> None:
        scheduler = ctx.lr_scheduler
        optimizer = getattr(scheduler, "optimizer", None)
        scheduler_state = copy.deepcopy(scheduler.state_dict())
        learning_rates = None if optimizer is None else [group["lr"] for group in optimizer.param_groups]
        try:
            # SRForge invokes this hook just before its scheduler step. Project that
            # pending step into the checkpoint, then restore live state for SRForge.
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(ctx.val_loss.total_weighted().mean())
            else:
                scheduler.step()
            runner_state = dict(ctx.runner_state)
            if optimizer is not None and "optimizer" in runner_state:
                runner_state["optimizer"] = optimizer.state_dict()
            for suffix in suffixes:
                save_checkpoint(
                    str(self.output_dir / f"checkpoint_{suffix}.pth"),
                    epoch=int(ctx.epoch),
                    runner_state=runner_state,
                    lr_scheduler=scheduler,
                    best_loss=self.best_loss,
                )
                torch.save(ctx.model.sr.state_dict(), self.output_dir / f"{self.architecture}_{suffix}.pth")
                if self.tracker is not None:
                    self.tracker.save_file(
                        str(self.output_dir / f"checkpoint_{suffix}.pth"), base_path=str(self.output_dir)
                    )
                    self.tracker.save_file(
                        str(self.output_dir / f"{self.architecture}_{suffix}.pth"), base_path=str(self.output_dir)
                    )
        finally:
            scheduler.load_state_dict(scheduler_state)
            if optimizer is not None and learning_rates is not None:
                for group, learning_rate in zip(optimizer.param_groups, learning_rates):
                    group["lr"] = learning_rate


def restore_local_checkpoint(path: str, model, runner, scheduler):
    checkpoint_path = Path(path).expanduser()
    checkpoint = load_checkpoint(str(checkpoint_path))
    if checkpoint.runner_state is not None:
        runner.load_training_state(checkpoint.runner_state)
    scheduler.load_state_dict(checkpoint.lr_scheduler_state)
    suffix = checkpoint_path.stem.removeprefix("checkpoint_")
    weights_path = checkpoint_path.with_name(f"{model.architecture}_{suffix}.pth")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Resume weights do not exist: {weights_path}")
    model.sr.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    if checkpoint.rng_states is not None:
        _restore_rng_states(checkpoint.rng_states)
    return checkpoint


__all__ = ["LocalCheckpointHook", "restore_local_checkpoint"]
