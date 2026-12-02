from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import torch
from srforge.training.context import Context
from srforge.training.hooks import Hook, hooks_into
from srforge.utils.checkpoint import _restore_rng_states, load_checkpoint, save_checkpoint
from task_driven_sr.training.archive import offload_epoch
from task_driven_sr.training.study_ocr import scenario_plate_metrics
from task_driven_sr.training.study_metrics import image_quality_metrics
from task_driven_sr.training.wandb_epochs import upload_epoch

logger = logging.getLogger(__name__)


class LocalCheckpointHook(Hook):
    """Write local metrics, resume state, and raw inference-compatible SR weights."""

    def __init__(self, output_dir: str, architecture: str, tracker=None,
                 plate_selection: bool = False, stable_epochs: int | None = None,
                 archive_epochs: bool = False, upload_epochs: bool = False) -> None:
        super().__init__()
        self.output_dir = Path(output_dir).expanduser()
        self.architecture = str(architecture).lower()
        self.tracker = tracker
        self.best_loss: float | None = None
        self.plate_selection = plate_selection
        # With a stable-decay LR schedule, keep the state after the constant phase as the "stable"
        # checkpoint: a run branched from it can lengthen that phase (schedule=wsd).
        self.stable_epochs = stable_epochs
        self.best_ocr = None
        self.archive_epochs = archive_epochs
        if upload_epochs and not archive_epochs:
            raise ValueError("upload_epochs requires archive_epochs")
        # Cluster jobs (Ray, fleet) lose their disk with the job, so each epoch also goes to W&B.
        self.upload_epochs = upload_epochs
        self.failed_uploads: list[tuple[int, bool]] = []
        self.epoch_storage: Path | None = None
        self.frozen_names: set[str] = set()
        self.saved = False

    @hooks_into("on_training_began")
    def restore_best(self, ctx: Context) -> None:
        if self.archive_epochs:
            folder = self.output_dir / "epochs"
            folder.mkdir(parents=True, exist_ok=True)
            frozen = {name: p.detach().cpu() for name, p in ctx.model.sr.named_parameters(remove_duplicate=False)
                      if not p.requires_grad}
            self.frozen_names = set(frozen)
            base = folder / "frozen.pth"
            if base.exists():
                saved = torch.load(base, map_location="cpu", weights_only=True)
                if saved.keys() != frozen.keys() or any(not torch.equal(saved[k], frozen[k]) for k in saved):
                    raise ValueError(f"Frozen weights disagree with the epoch archive in {folder}")
            elif frozen:
                _save_weights(frozen, base)
            if frozen and self.epoch_storage is not None:
                offload_epoch(base, self.epoch_storage)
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
            # Without a commit W&B holds the epoch back until the next one starts.
            self.tracker.commit(step=int(ctx.epoch))
        suffixes = []
        improved = self.best_loss is None or value < self.best_loss
        if self.plate_selection:
            improved = self.best_ocr is None or (exact, -cer) > (self.best_ocr["exact"], -self.best_ocr["cer"])
        if improved:
            self.best_loss = value
            if self.plate_selection:
                self.best_ocr = {"exact": exact, "cer": cer}
            suffixes.append("best")
        suffixes.append("last")
        if self.stable_epochs is not None and ctx.epoch + 1 == self.stable_epochs:
            suffixes.append("stable")
        self._save(ctx, suffixes)
        self.saved = True
        if self.archive_epochs:
            state = ctx.model.sr.state_dict()
            for name in self.frozen_names:
                del state[name]
            path = self.output_dir / "epochs" / f"{ctx.epoch + 1:03d}.pth"
            _save_weights(state, path)
            if self.upload_epochs:
                self._upload(ctx.epoch + 1, "best" in suffixes, self.output_dir / "checkpoint_last.pth")
            if self.epoch_storage is not None:
                offload_epoch(path, self.epoch_storage)

    def _upload(self, epoch: int, best: bool, checkpoint: Path | None) -> None:
        run = getattr(getattr(self.tracker, "_wandb", None), "run", None)
        if run is None or run.settings.mode != "online":
            raise RuntimeError("upload_epochs needs an online W&B run")
        folder = self.output_dir / "epochs"
        try:
            upload_epoch(run, epoch, folder / f"{epoch:03d}.pth", checkpoint, folder / "frozen.pth", best=best)
        except Exception as error:
            # The local snapshot stays; publish_final retries before the run ends.
            logger.warning("W&B upload of epoch %d failed: %r", epoch, error)
            self.failed_uploads.append((epoch, best))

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
            _save_weights(ctx.model.sr.state_dict(), weights_path)

    def publish_final(self) -> None:
        if self.tracker is None or not self.saved:
            return
        failed, self.failed_uploads = self.failed_uploads, []
        for epoch, _ in failed:
            # The resume state of a past epoch is gone; its weights remain complete. A late
            # retry must not move the best alias away from a newer best epoch.
            self._upload(epoch, False, None)
        for suffix in ("best", "last", "stable"):
            checkpoint = self.output_dir / f"checkpoint_{suffix}.pth"
            weights = self.output_dir / f"{self.architecture}_{suffix}.pth"
            # A resume into a new directory can finish without a new best or past the stable phase.
            if suffix != "last" and not checkpoint.exists() and not weights.exists():
                continue
            for path in (checkpoint, weights):
                self.tracker.save_file(str(path), base_path=str(self.output_dir))
        if self.failed_uploads:
            raise RuntimeError(f"Epochs missing from W&B: {[epoch for epoch, _ in self.failed_uploads]}")


def _save_weights(state, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_epoch_weights(path: str | Path) -> dict:
    """Reconstruct an archived SR state dict for strict loading on any device."""
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    frozen = path.with_name("frozen.pth")
    if frozen.is_file():
        state.update(torch.load(frozen, map_location="cpu", weights_only=True))
    return state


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


__all__ = ["LocalCheckpointHook", "load_epoch_weights", "restore_local_checkpoint"]
