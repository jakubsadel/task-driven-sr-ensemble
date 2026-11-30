from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from srforge.training.context import Context
from srforge.training.hooks import Hook, hooks_into
from srforge.utils.checkpoint import _restore_rng_states, load_checkpoint, save_checkpoint
from task_driven_sr.training.study_ocr import scenario_plate_metrics
from task_driven_sr.training.study_metrics import image_quality_metrics


class LocalCheckpointHook(Hook):
    """Write local metrics, resume state, and raw inference-compatible SR weights."""

    def __init__(self, output_dir: str, architecture: str, tracker=None,
                 plate_selection: bool = False, primary_epochs: int | None = None) -> None:
        super().__init__()
        self.output_dir = Path(output_dir).expanduser()
        self.architecture = str(architecture).lower()
        self.tracker = tracker
        self.best_loss: float | None = None
        self.plate_selection = plate_selection
        self.primary_epochs = primary_epochs
        self.best_ocr = None

    @hooks_into("on_training_began")
    def restore_best(self, ctx: Context) -> None:
        if ctx.best_losses is not None:
            value = ctx.best_losses.get("total")
            self.best_loss = None if value is None else float(value)
            if self.plate_selection:
                self.best_ocr = ctx.best_losses.get("per_metric")

    @hooks_into("on_trainer_epoch_finished")
    def save(self, ctx: Context) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        train_metrics = self._plain_metrics(ctx.train_loss.as_summary_dict())
        val_metrics = self._plain_metrics(ctx.val_loss.as_summary_dict())
        if "image_quality" in ctx.val_loss:
            val_metrics.update(image_quality_metrics(ctx.val_loss["image_quality"].as_raw()))
        value = float(ctx.val_loss.total_weighted().mean().detach().cpu())
        if self.plate_selection:
            parts = ctx.val_loss["plate_ocr"].as_raw()
            if "A_scenes" in parts:
                val_metrics.update(scenario_plate_metrics(parts))
            else:
                raw = val_metrics["raw"]
                val_metrics.update(plate_exact_match=raw["plate_ocr.exact"],
                                   cer=raw["plate_ocr.edits"] / raw["plate_ocr.chars"])
            exact, cer = val_metrics["plate_exact_match"], val_metrics["cer"]
        record = {"epoch": int(ctx.epoch), "train": train_metrics, "validation": val_metrics}
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if self.tracker is not None:
            flattened = {f"train/{key}": value for key, value in train_metrics.items()}
            flattened.update({f"validation/{key}": value for key, value in val_metrics.items()})
            self.tracker.log_metrics(flattened, step=int(ctx.epoch))
        suffixes = []
        extended = self.primary_epochs is not None and ctx.epoch >= self.primary_epochs
        improved = self.best_loss is None or value < self.best_loss
        if self.plate_selection:
            improved = self.best_ocr is None or (exact, -cer) > (self.best_ocr["exact"], -self.best_ocr["cer"])
        if improved and not extended:
            self.best_loss = value
            if self.plate_selection:
                self.best_ocr = {"exact": exact, "cer": cer}
            suffixes.append("best")
        suffixes.append("extended_last" if extended else "last")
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
        optimizer = ctx.optimizers["optimizer"]
        # The trainer fires this hook before stepping its SchedulerGroup. Step a
        # copy for the checkpoint, sharing only parameters and optimizer moments.
        # The live group's LR and scheduler counters advance in the trainer.
        shared = {id(optimizer.state): optimizer.state}
        shared.update({id(group["params"]): group["params"] for group in optimizer.param_groups})
        scheduler, checkpoint_optimizer = copy.deepcopy((ctx.lr_scheduler, optimizer), shared)
        scheduler.step(ctx.val_loss.total_weighted().mean())
        runner_state = {**ctx.runner_state, "optimizer": checkpoint_optimizer.state_dict()}
        for suffix in suffixes:
            checkpoint_path = self.output_dir / f"checkpoint_{suffix}.pth"
            weights_path = self.output_dir / f"{self.architecture}_{suffix}.pth"
            save_checkpoint(
                str(checkpoint_path),
                epoch=int(ctx.epoch),
                runner_state=runner_state,
                lr_scheduler=scheduler,
                best_loss=self.best_loss,
                best_per_metric=self.best_ocr,
            )
            torch.save(ctx.model.sr.state_dict(), weights_path)
            if self.tracker is not None:
                self.tracker.save_file(str(checkpoint_path), base_path=str(self.output_dir))
                self.tracker.save_file(str(weights_path), base_path=str(self.output_dir))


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
