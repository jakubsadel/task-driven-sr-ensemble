"""Per-epoch weights in W&B for runs on machines whose disks are lost with the job.

On the Ray cluster every epoch becomes one version of the run's ``restore-epochs-<run id>``
artifact. A version holds the trainable SR weights of that epoch (``NNN.pth``, 1-based),
the frozen weights shared by every epoch (``frozen.pth``; W&B stores identical files
once) and the resume state of that epoch (``checkpoint.pth``). Aliases mark
``epoch-NNN``, ``latest`` and ``best``.

``restore`` rebuilds the files ``train.py --resume`` needs after a lost job. ``archive``
downloads finished runs into the layout of the local archive on D, verifies every file,
and writes ``sha256.json``. ``prune`` then deletes the epoch versions from W&B. It
compares them with that archive first and deletes only with ``--apply``. The run files
``best`` and ``last`` stay in W&B.

    python -m task_driven_sr.training.wandb_epochs archive --group restore-stage2
    python -m task_driven_sr.training.wandb_epochs prune --group restore-stage2 [--apply]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

ARTIFACT_TYPE = "restore-epoch"
ENTITY, PROJECT = "task-driven-misr", "xtreme-lpr"
DEFAULT_ARCHIVE = Path("/mnt/d/RESTORE/checkpoints")
logger = logging.getLogger(__name__)


def artifact_name(run_id: str) -> str:
    return f"restore-epochs-{run_id}"


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def upload_epoch(run, epoch: int, weights: Path, checkpoint: Path | None, frozen: Path | None,
                 *, best: bool, timeout: float = 900) -> str:
    """Commit one epoch and wait until W&B has stored it."""
    import wandb

    files = {f"{epoch:03d}.pth": Path(weights)}
    if checkpoint is not None:
        files["checkpoint.pth"] = Path(checkpoint)
    if frozen is not None and Path(frozen).is_file():
        files["frozen.pth"] = Path(frozen)
    metadata = {"epoch": epoch, "best": best, "files": {name: sha256(path) for name, path in files.items()}}
    artifact = wandb.Artifact(artifact_name(run.id), type=ARTIFACT_TYPE, metadata=metadata)
    for name, path in files.items():
        artifact.add_file(str(path), name=name)
    aliases = ["latest", f"epoch-{epoch:03d}"] + (["best"] if best else [])
    logged = run.log_artifact(artifact, aliases=aliases)
    logged.wait(timeout=timeout)
    return logged.qualified_name


def _download(artifact, directory: Path) -> dict:
    """Download one version and check every file against the SHA-256 recorded at upload."""
    artifact.download(root=str(directory), skip_cache=True)
    for name, expected in artifact.metadata["files"].items():
        if sha256(directory / name) != expected:
            raise OSError(f"Checksum mismatch for {name} of {artifact.qualified_name}")
    return artifact.metadata


def _merged_weights(directory: Path, epoch: int) -> dict:
    state = torch.load(directory / f"{epoch:03d}.pth", map_location="cpu", weights_only=True)
    frozen = directory / "frozen.pth"
    if frozen.is_file():
        state.update(torch.load(frozen, map_location="cpu", weights_only=True))
    return state


def restore(run_path: str, output_dir: Path, architecture: str, allow_missing: bool = False,
            epoch: int | None = None) -> dict:
    """Write ``checkpoint_{last,best}.pth`` and the matching SR weights of a run's latest upload.

    With ``allow_missing`` a run without uploads (a new run with a fixed ID) restores nothing.
    With ``epoch``, write only ``checkpoint_last.pth`` and its weights, from that epoch's upload:
    the start of a new run that continues another one, e.g. an LR cooldown from a constant-LR run.
    """
    import wandb

    entity, project, run_id = run_path.split("/")
    output_dir.mkdir(parents=True, exist_ok=True)
    api = wandb.Api(timeout=120)
    restored = {}
    aliases = (("latest", "last"), ("best", "best")) if epoch is None else ((f"epoch-{epoch:03d}", "last"),)
    for alias, suffix in aliases:
        name = f"{entity}/{project}/{artifact_name(run_id)}:{alias}"
        # Ask explicitly: a network error must not look like a new run and restart training.
        if not api.artifact_exists(name, type=ARTIFACT_TYPE):
            if epoch is not None:
                raise FileNotFoundError(f"{name} does not exist")
            if alias == "latest" and not allow_missing:
                raise FileNotFoundError(f"{name} does not exist")
            if alias == "latest":
                return restored
            continue  # no validation improvement uploaded yet
        artifact = api.artifact(name, type=ARTIFACT_TYPE)
        with TemporaryDirectory(dir=output_dir) as temp:
            metadata = _download(artifact, Path(temp))
            uploaded = metadata["epoch"]
            if epoch is not None and uploaded != epoch:
                raise ValueError(f"{artifact.qualified_name} holds epoch {uploaded}, not {epoch}")
            if "checkpoint.pth" not in metadata["files"]:
                raise ValueError(f"{artifact.qualified_name} has no resume state")
            state = torch.load(Path(temp) / "checkpoint.pth", map_location="cpu", weights_only=False)
            if int(state["epoch"]) != uploaded - 1:
                raise ValueError(f"{artifact.qualified_name} pairs epoch {uploaded} with state of {state['epoch'] + 1}")
            torch.save(_merged_weights(Path(temp), uploaded), output_dir / f"{architecture}_{suffix}.pth")
            shutil.copyfile(Path(temp) / "checkpoint.pth", output_dir / f"checkpoint_{suffix}.pth")
        restored[suffix] = uploaded
    return restored


def _runs(api, group: str | None, run_ids: list[str]):
    if run_ids:
        return [api.run(f"{ENTITY}/{PROJECT}/{run_id}") for run_id in run_ids]
    return list(api.runs(f"{ENTITY}/{PROJECT}", filters={"group": group}))


def _versions(api, run_id: str) -> list:
    collection = f"{ENTITY}/{PROJECT}/{artifact_name(run_id)}"
    if not api.artifact_collection_exists(collection, type=ARTIFACT_TYPE):
        return []
    versions = list(api.artifacts(ARTIFACT_TYPE, collection, per_page=100))
    by_epoch = {}
    for version in versions:
        epoch = version.metadata["epoch"]
        # A resumed run may upload an epoch twice; the later version is the one training continued from.
        if epoch not in by_epoch or int(version.version[1:]) > int(by_epoch[epoch].version[1:]):
            by_epoch[epoch] = version
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def destination(run, archive_root: Path) -> Path:
    seed = int(run.config.get("study", {}).get("seed", 42))
    name = re.sub(r"[^\w.-]+", "-", run.name).strip(" .-")
    if not re.search(rf"(?:^|[-_])seed-?{seed}(?:$|[-_])", name, re.I):
        name += f"-seed{seed}"
    return archive_root / (run.group or "ungrouped") / f"{run.id}__{name}"


def archive(run, archive_root: Path, first_epoch: int = 1) -> Path:
    """Download every epoch and the final run files of one finished run, verified, into the archive.

    ``first_epoch`` > 1 archives a run branched from another run's epoch (``train.sh`` with
    ``RESTORE_INIT_FROM``), which uploads only the epochs after it.
    """
    if run.state != "finished":
        raise RuntimeError(f"{run.id} is {run.state}; archive finished runs only")
    api_versions = _versions(_api(), run.id)
    dest = destination(run, archive_root)
    config = dict(run.config)
    architecture = config["architecture"]
    expected = int(config["training"]["epochs"])
    epochs = [version.metadata["epoch"] for version in api_versions]
    if epochs != list(range(first_epoch, expected + 1)):
        missing = sorted(set(range(first_epoch, expected + 1)) - set(epochs))
        raise RuntimeError(f"{run.id} lacks epoch uploads {missing}")
    if (dest / "sha256.json").is_file():
        verify_archive(dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".copy-") as temp:
        staged = Path(temp) / "run"
        (staged / "epochs").mkdir(parents=True)
        digests, frozen = {}, None
        for version in api_versions:
            with TemporaryDirectory(dir=temp) as download:
                metadata = _download(version, Path(download))
                name = f"{metadata['epoch']:03d}.pth"
                shutil.copyfile(Path(download) / name, staged / "epochs" / name)
                digests[f"epochs/{name}"] = metadata["files"][name]
                if "frozen.pth" in metadata["files"]:
                    if frozen is None:
                        frozen = metadata["files"]["frozen.pth"]
                        shutil.copyfile(Path(download) / "frozen.pth", staged / "epochs" / "frozen.pth")
                        digests["epochs/frozen.pth"] = frozen
                    elif metadata["files"]["frozen.pth"] != frozen:
                        raise ValueError(f"{run.id}: frozen weights differ between epochs")
        published = {f.name: f for f in run.files(per_page=200)}
        for suffix in ("best", "last", "extended_last"):
            for name in (f"checkpoint_{suffix}.pth", f"{architecture}_{suffix}.pth"):
                if name in published:
                    published[name].download(root=str(staged), replace=True).close()
                    digests[name] = sha256(staged / name)
        # Runs extended past the primary budget publish their final epoch as extended_last.
        final_name = next(name for name in (f"{architecture}_extended_last.pth", f"{architecture}_last.pth")
                          if (staged / name).is_file())
        last = torch.load(staged / final_name, map_location="cpu", weights_only=True)
        final = _merged_weights(staged / "epochs", expected)
        if last.keys() != final.keys() or any(not torch.equal(last[k], final[k]) for k in last):
            raise ValueError(f"{run.id}: published {final_name} differs from epoch {expected}")
        (staged / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        identity = {"id": run.id, "name": run.name, "path": "/".join(run.path), "group": run.group}
        (staged / "wandb-run.json").write_text(json.dumps(identity, indent=2) + "\n")
        with (staged / "wandb-history.jsonl").open("w") as stream:
            for row in run.scan_history():
                stream.write(json.dumps(row, default=str) + "\n")
        for name in ("config_resolved.yaml", "wandb-run.json", "wandb-history.jsonl"):
            digests[name] = sha256(staged / name)
        (staged / "sha256.json").write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
        verify_archive(staged)
        staged.rename(dest)
    return dest


def verify_archive(directory: Path) -> dict:
    digests = json.loads((directory / "sha256.json").read_text())
    for name, expected in digests.items():
        if sha256(directory / name) != expected:
            raise OSError(f"Checksum mismatch in archive: {directory / name}")
    return digests


def prune(run, archive_root: Path, apply: bool) -> int:
    """Delete a run's epoch versions after matching each against the verified archive."""
    dest = destination(run, archive_root)
    digests = verify_archive(dest)
    collection = f"{ENTITY}/{PROJECT}/{artifact_name(run.id)}"
    if not _api().artifact_collection_exists(collection, type=ARTIFACT_TYPE):
        return 0
    versions = list(_api().artifacts(ARTIFACT_TYPE, collection, per_page=100))
    for version in versions:
        files = version.metadata["files"]
        name = f"{version.metadata['epoch']:03d}.pth"
        if digests.get(f"epochs/{name}") != files[name]:
            raise ValueError(f"{version.qualified_name} differs from the archive {dest}")
        if "frozen.pth" in files and digests.get("epochs/frozen.pth") != files["frozen.pth"]:
            raise ValueError(f"{version.qualified_name} frozen weights differ from the archive")
    if apply:
        for version in versions:
            version.delete(delete_aliases=True)
    return len(versions)


_API = None


def _api():
    global _API
    if _API is None:
        import wandb

        _API = wandb.Api(timeout=120)
    return _API


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    restore_parser = sub.add_parser("restore", help="rebuild resume files of a run from its latest upload")
    restore_parser.add_argument("--run", required=True, help="entity/project/run id")
    restore_parser.add_argument("--output", type=Path, required=True)
    restore_parser.add_argument("--architecture", required=True)
    restore_parser.add_argument("--allow-missing", action="store_true", help="a run without uploads is new")
    restore_parser.add_argument("--epoch", type=int, help="restore this epoch as the last one, not the latest upload")
    for name in ("archive", "prune"):
        command = sub.add_parser(name)
        command.add_argument("--group", default="restore-stage2")
        command.add_argument("--run", action="append", default=[], help="run id; repeat, or omit for the group")
        command.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
        if name == "archive":
            command.add_argument("--first-epoch", type=int, default=1,
                                 help="first uploaded epoch of a run branched from another run (RESTORE_INIT_FROM)")
        if name == "prune":
            command.add_argument("--apply", action="store_true", help="delete; without it only report")
    args = parser.parse_args(argv)
    if args.command == "restore":
        print(json.dumps(restore(args.run, args.output, args.architecture, args.allow_missing, args.epoch)))
        return 0
    for run in _runs(_api(), args.group, args.run):
        if run.state != "finished":
            print(json.dumps({"run": run.id, "name": run.name, "skipped": run.state}))
            continue
        if args.command == "archive":
            print(json.dumps({"run": run.id, "name": run.name,
                              "archive": str(archive(run, args.archive_root, args.first_epoch))}))
        else:
            count = prune(run, args.archive_root, args.apply)
            print(json.dumps({"run": run.id, "name": run.name, "versions": count,
                              "deleted" if args.apply else "would_delete": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
