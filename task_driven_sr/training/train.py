from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import torch
from omegaconf import DictConfig, OmegaConf
from srforge import init
from srforge.config import ConfigResolver as _ConfigResolver  # registers ${ref:...}
from srforge.data.loader import DataLoaderFactory

from task_driven_sr.training.archive import archive_destination, archive_run, configured_archive_root, pending_epochs
from task_driven_sr.training.checkpointing import LocalCheckpointHook, restore_local_checkpoint
from task_driven_sr.training.study import StudySampler, set_study_budget


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a RESTORE super-resolution branch with SR-Forge")
    parser.add_argument("--config", required=True, help="training YAML, e.g. configs/training/rams_image.yaml")
    parser.add_argument("--paths", help="optional local replacement for configs/paths.yaml")
    parser.add_argument("--resume", help="checkpoint_last.pth from an interrupted run")
    parser.add_argument("--print-config", action="store_true", help="print the composed recipe and exit")
    parser.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    return parser


def _migrate_legacy_rgb_recipe(cfg: DictConfig) -> None:
    """Keep the objective of archived RAMS/SBFBurst RGB recipes on SR-Forge 0.16."""
    if OmegaConf.select(cfg, "loss._target") != "srforge.loss.LossCombiner":
        return
    rgb_datasets = {
        "task_driven_sr.training.data.RLPRBurstDataset",
        "task_driven_sr.training.data.UFPRBurstDataset",
    }
    if any(
        OmegaConf.select(cfg, f"dataset.{split}._target") not in rgb_datasets
        for split in ("training", "validation")
    ):
        return
    cfg.loss._target = "srforge.metrics.LossCombiner"
    for term in OmegaConf.select(cfg, "loss.params.losses", default=[]):
        if not isinstance(term, DictConfig) or term.get("_target") != "srforge.loss.metrics.L1":
            continue
        term._target = "srforge.metrics.regression.L1"
        if (
            OmegaConf.select(term, "io.inputs") == {"x": "sr", "y": "hr", "y_mask": "hr_valid_mask"}
            and OmegaConf.select(term, "params.reduction", default="mean") == "mean"
        ):
            old_weight = OmegaConf.select(term, "params.weight", default=1.0)
            OmegaConf.update(term, "params.weight", 3 * old_weight)


def load_config(config_path: str, paths_path: str | None = None, overrides: Sequence[str] = ()) -> DictConfig:
    config_file = Path(config_path).expanduser().resolve()
    cfg = OmegaConf.load(config_file)
    composed = "defaults" in cfg
    if composed:
        from hydra import compose, initialize_config_dir

        # Hydra selects groups; value overrides are applied after local paths.
        groups, values = [], []
        for override in overrides:
            key = override.partition("=")[0]
            (groups if (config_file.parent / key).is_dir() else values).append(override)
        with initialize_config_dir(config_dir=str(config_file.parent), version_base=None):
            cfg = compose(config_name=config_file.stem, overrides=groups)
        OmegaConf.set_struct(cfg, False)
        overrides = values
    default_paths = cfg.pop("paths_file", None)
    if paths_path or default_paths or "paths" not in cfg:
        selected_paths = Path(paths_path or default_paths or "configs/paths.yaml").expanduser()
        if not selected_paths.is_absolute():
            repository_candidate = config_file.parents[2] / selected_paths
            selected_paths = repository_candidate if repository_candidate.is_file() else selected_paths.resolve()
        paths = OmegaConf.load(selected_paths)
        cfg.paths = OmegaConf.merge(cfg.paths, paths) if composed and "paths" in cfg else paths
    if overrides:
        cli = OmegaConf.from_dotlist(list(overrides))
        if "output_dir" in cli and OmegaConf.select(cfg, "checkpoint_hook.params.output_dir") == cfg.output_dir:
            # A saved config has expanded this reference into the previous run's path.
            cfg.checkpoint_hook.params.output_dir = "${output_dir}"
        system = cli.get("system", {})
        if "mixed_precision" in system and "precision" not in system:
            # Keep the pre-0.16 CLI override working with the new recipes.
            system["precision"] = "fp16" if system["mixed_precision"] else "fp32"
        cfg = OmegaConf.merge(cfg, cli)
    tracking_cfg = cfg.paths.get("tracking", {})
    if bool(tracking_cfg.get("enabled", False)):
        project = str(tracking_cfg.get("project") or "").strip()
        if not project or project == "YOUR_WANDB_PROJECT":
            raise ValueError("paths.tracking.project must be set when paths.tracking.enabled=true")
        cfg.tracker = OmegaConf.create({
            "_target": "srforge.tracking.WandbTracker",
            "params": {
                "project": project,
                "entity": tracking_cfg.get("entity"),
                "name": tracking_cfg.get("name"),
                "group": tracking_cfg.get("group"),
                "mode": tracking_cfg.get("mode", "online"),
                "dir": cfg.output_dir,
                # A Ray resume continues the W&B run whose epoch artifacts it downloaded.
                "run_id": tracking_cfg.get("run_id"),
                "resume": tracking_cfg.get("resume", "allow"),
            },
        })
    if composed and "study" in cfg:
        set_study_budget(cfg)
    OmegaConf.resolve(cfg)
    _migrate_legacy_rgb_recipe(cfg)
    return cfg


def run(cfg: DictConfig, *, resume: str | None = None):
    output_dir = Path(cfg.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config_resolved.yaml", resolve=True)
    requested_device = str(cfg.system.device).lower()
    if requested_device.startswith("cuda:") and requested_device != "cuda:0":
        raise ValueError(
            "Only logical cuda:0 is supported by the PWC/CuPy backend. "
            "Select a physical GPU with CUDA_VISIBLE_DEVICES=N and keep system.device=cuda:0."
        )
    if requested_device == "cuda":
        cfg.system.device = "cuda:0"
        requested_device = "cuda:0"
    if requested_device == "cuda:0":
        torch.cuda.set_device(0)
    resolver = init(cfg, output_dir=str(output_dir), log_level=cfg.system.log_level)

    runtime_cfg = resolver.config
    model = resolver(runtime_cfg.model)
    device = torch.device(str(cfg.system.device))
    model.to(device)
    train_dataset = resolver(runtime_cfg.dataset.training)
    validation_dataset = resolver(runtime_cfg.dataset.validation)
    sampling = {"shuffle": True}
    if "study" in cfg:
        draws = cfg.training.updates_per_epoch * cfg.study.effective_batch
        sampling = {"shuffle": False, "sampler": StudySampler(train_dataset, draws, cfg.study.seed)}
    train_loader = DataLoaderFactory(
        train_dataset,
        batch_size=int(cfg.training.batch_size),
        **sampling,
        num_workers=int(cfg.training.num_workers),
        device=str(device),
        pin_memory=device.type == "cuda",
    ).get_loader()
    validation_loader = DataLoaderFactory(
        validation_dataset,
        batch_size=int(cfg.training.get("validation_batch_size", 1)),
        shuffle=False,
        num_workers=int(cfg.training.get("validation_num_workers", 0)),
        device=str(device),
        pin_memory=device.type == "cuda",
    ).get_loader()

    trainer = resolver(runtime_cfg.trainer)
    tracker = resolver(runtime_cfg.tracker)
    if bool(cfg.training.get("sanity_check", True)):
        trainer.sanity_check(train_loader, validation_loader)
    tracker.log_config(OmegaConf.to_container(cfg, resolve=True))
    if "study" in cfg and tracker.run_id:
        identity = {"id": tracker.run_id, "name": tracker.run_name, "path": tracker.run_path,
                    "group": cfg.tracker.params.get("group")}
        (output_dir / "wandb-run.json").write_text(json.dumps(identity, indent=2) + "\n")
    archive_root = configured_archive_root(cfg.paths.get("archive_root"))
    if archive_root is not None and os.name == "posix":
        for hook in trainer.hooks:
            if isinstance(hook, LocalCheckpointHook) and hook.archive_epochs:
                hook.epoch_storage = pending_epochs(archive_destination(output_dir, archive_root))
    resume_path = resume or cfg.get("resume")
    checkpoint = None
    if resume_path:
        checkpoint = restore_local_checkpoint(
            str(resume_path), model, trainer.training_runner, trainer.lr_scheduler,
        )
    trainer.restore(checkpoint)
    trainer.train(int(cfg.training.epochs), train_loader, validation_loader)
    for hook in trainer.hooks:
        if isinstance(hook, LocalCheckpointHook):
            hook.publish_final()
    tracker.finish(0)
    if archive_root is not None:
        print(f"Verified training archive at {archive_run(output_dir, archive_root)}")
    return model, trainer


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.paths, args.overrides)
    if args.print_config:
        print(OmegaConf.to_yaml(cfg, resolve=True), end="")
        return 0
    run(cfg, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "load_config", "main", "run"]
