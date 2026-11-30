"""Archive completed RESTORE runs and verify the copy before publishing it."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def _folder_name(value: str) -> str:
    name = re.sub(r"[^\w.-]+", "-", value).strip(" .-")
    if not name:
        raise ValueError(f"Empty archive folder name for {value!r}")
    return name


def archive_destination(run_dir: Path, archive_root: Path) -> Path:
    config = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())
    model = config["architecture"]
    variant, seed = config["variant"]["name"], config["study"]["seed"]
    identity = run_dir / "wandb-run.json"
    if identity.is_file():
        run = json.loads(identity.read_text())
        group = _folder_name(run.get("group") or variant)
        name = _folder_name(run["name"])
        if not re.search(rf"(?:^|[-_])seed-?{int(seed)}(?:$|[-_])", name, re.I):
            name += f"-seed{seed}"
        dest = archive_root / group / f"{_folder_name(run['id'])}__{name}"
    else:
        dest = archive_root / _folder_name(model) / f"{_folder_name(variant)}-seed{seed}"
    dest = dest.resolve()
    if dest.is_relative_to(run_dir.resolve()):
        raise ValueError("Select an archive directory outside the training run")
    return dest


def pending_epochs(destination: Path) -> Path:
    return destination.parent / f".{destination.name}.epochs"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _replace_with_link(source: Path, target: Path) -> None:
    with TemporaryDirectory(dir=source.parent) as temp:
        link = Path(temp) / source.name
        link.symlink_to(target.resolve(strict=True))
        link.replace(source)


def offload_epoch(source: Path, folder: Path) -> None:
    """Replace a completed local snapshot only after verifying its archive copy."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    if source.resolve(strict=True) == target.resolve():
        return
    digest = _digest(source)
    if target.exists():
        if _digest(target) != digest:
            raise FileExistsError(f"Different epoch weights already exist at {target}")
    else:
        with TemporaryDirectory(dir=folder) as temp:
            copy = Path(temp) / source.name
            shutil.copyfile(source, copy)
            if _digest(copy) != digest:
                raise OSError(f"Checksum mismatch for {copy}")
            copy.replace(target)
    _replace_with_link(source, target)


def release_epoch_copies(run_dir: Path, destination: Path) -> None:
    """Point local epoch paths at the verified final archive and retire staging files."""
    manifest = json.loads((destination / "sha256.json").read_text())
    pending = pending_epochs(destination)
    for source in sorted((run_dir / "epochs").glob("*.pth")):
        name = f"epochs/{source.name}"
        target = destination / name
        expected = manifest[name]
        if _digest(target) != expected:
            raise OSError(f"Checksum mismatch for {target}")
        if source.resolve(strict=True) != target.resolve():
            if _digest(source) != expected:
                raise OSError(f"Local epoch differs from archive: {source}")
            _replace_with_link(source, target)
        temporary = pending / source.name
        if temporary.exists() and _digest(temporary) == expected:
            temporary.unlink()
    if pending.exists() and not any(pending.iterdir()):
        pending.rmdir()


def archive_run(run_dir: Path, archive_root: Path) -> Path:
    run_dir = run_dir.resolve()
    dest = archive_destination(run_dir, archive_root)
    config = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())
    model = config["architecture"]
    identity = run_dir / "wandb-run.json"
    files = [run_dir / "config_resolved.yaml", run_dir / "metrics.jsonl",
             run_dir / f"{model}_last.pth", run_dir / "checkpoint_last.pth"]
    if identity.is_file():
        files.append(identity)
    for suffix in ("best", "extended_last"):
        pair = [run_dir / f"{model}_{suffix}.pth", run_dir / f"checkpoint_{suffix}.pth"]
        if any(p.exists() for p in pair):
            files.extend(pair)
    files.extend(sorted((run_dir / "epochs").glob("*.pth")))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".copy-") as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        digests = {}
        for source in files:
            relative = source.relative_to(run_dir)
            copy = staged / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)
            with source.open("rb") as src, copy.open("rb") as dst:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
                if hashlib.file_digest(dst, "sha256").hexdigest() != digest:
                    raise OSError(f"Checksum mismatch for {copy}")
            digests[relative.as_posix()] = digest
        manifest = "sha256.json"
        (staged / manifest).write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
        if dest.exists():
            saved_digests = json.loads((dest / manifest).read_text())
            for name, digest in saved_digests.items():
                if _digest(dest / name) != digest:
                    raise OSError(f"Checksum mismatch in existing archive: {dest / name}")
            if saved_digests != digests:
                raise FileExistsError(f"A different run is already archived in {dest}")
        else:
            staged.rename(dest)
    if os.name == "posix":
        release_epoch_copies(run_dir, dest)
    return dest


def configured_archive_root(setting: str | None) -> Path | None:
    if setting == "auto":
        path = Path("D:/RESTORE/checkpoints" if os.name == "nt" else "/mnt/d/RESTORE/checkpoints")
        return path if path.is_dir() else None
    return Path(setting).expanduser() if setting else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("archive_root", type=Path)
    args = parser.parse_args()
    print(archive_run(args.run_dir, args.archive_root))
