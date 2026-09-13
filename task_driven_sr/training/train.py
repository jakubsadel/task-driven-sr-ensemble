from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import torch
from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
from srforge import init
from srforge.config import ConfigResolver as _ConfigResolver  # registers ${ref:...}
from srforge.data.loader import DataLoaderFactory

from task_driven_sr.training.checkpointing import restore_local_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RAMS or SBFBurst with SRForge")
    parser.add_argument("--config", required=True, help="training YAML, e.g. configs/training/rams_image.yaml")
    parser.add_argument("--paths", help="optional local replacement for configs/paths.yaml")
    parser.add_argument("--resume", help="checkpoint_last.pth from an interrupted run")
    parser.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    return parser


def load_config(config_path: str, paths_path: str | None = None, overrides: Sequence[str] = ()) -> DictConfig:
    config_file = Path(config_path).expanduser().resolve()
    cfg = OmegaConf.load(config_file)
    default_paths = cfg.pop("paths_file", "configs/paths.yaml")
    selected_paths = Path(paths_path or default_paths).expanduser()
    if not selected_paths.is_absolute():
        repository_candidate = config_file.parents[2] / selected_paths
        selected_paths = repository_candidate if repository_candidate.is_file() else selected_paths.resolve()
    paths = OmegaConf.load(selected_paths)
    cfg.paths = paths
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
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
            },
        })
    OmegaConf.resolve(cfg)
    return cfg


def _initialize_srforge(cfg: DictConfig, output_dir: Path):
    with initialize(version_base=None):
        framework_cfg = compose(config_name=None, return_hydra_config=True)
    with open_dict(framework_cfg.hydra):
        framework_cfg.hydra.runtime.output_dir = str(output_dir)
        framework_cfg.hydra.runtime.cwd = str(Path.cwd())
        framework_cfg.hydra.job.id = "local"
        framework_cfg.hydra.job.num = 0
        framework_cfg.hydra.hydra_help.hydra_help = ""
    OmegaConf.set_struct(framework_cfg, False)
    framework_cfg = OmegaConf.merge(framework_cfg, cfg)
    HydraConfig.instance().set_config(framework_cfg)
    return init(framework_cfg, log_level=getattr(logging, str(cfg.system.log_level).upper()))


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
    resolver = _initialize_srforge(cfg, output_dir)

    runtime_cfg = resolver.config
    model = resolver(runtime_cfg.model)
    device = torch.device(str(cfg.system.device))
    model.to(device)
    train_dataset = resolver(runtime_cfg.dataset.training)
    validation_dataset = resolver(runtime_cfg.dataset.validation)
    train_loader = DataLoaderFactory(
        train_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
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
    resume_path = resume or cfg.get("resume")
    checkpoint = None
    if resume_path:
        checkpoint = restore_local_checkpoint(
            str(resume_path), model, trainer.training_runner, trainer.lr_scheduler,
        )
    trainer.restore(checkpoint)
    trainer.train(int(cfg.training.epochs), train_loader, validation_loader)
    tracker.finish(0)
    return model, trainer


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.paths, args.overrides)
    run(cfg, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "load_config", "main", "run"]
