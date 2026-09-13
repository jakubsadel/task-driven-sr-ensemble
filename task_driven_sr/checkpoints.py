"""Install or verify the exact checkpoint files used by this release."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import yaml


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def install(manifest: Path, destination: Path, *, source_dir: Path | None = None,
            verify_only: bool = False, selection: str = "inference") -> None:
    records = yaml.safe_load(manifest.read_text(encoding="utf-8"))["files"]
    for item in records:
        if selection != "all" and selection not in item["sets"]:
            continue
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid checkpoint path: {relative}")
        target = destination / relative
        expected = item["sha256"]
        if target.is_file() and _digest(target) == expected:
            print(f"Verified {relative}")
            continue
        if verify_only:
            raise ValueError(f"Missing file or SHA-256 mismatch: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                if source_dir is not None:
                    with (source_dir / relative).open("rb") as incoming:
                        shutil.copyfileobj(incoming, output)
                else:
                    with urlopen(item["url"], timeout=60) as incoming:
                        shutil.copyfileobj(incoming, output)
            if _digest(temporary) != expected:
                raise ValueError(f"SHA-256 mismatch for {relative}; destination was not replaced")
            temporary.replace(target)
            print(f"Installed {relative}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("checkpoints/manifest.yaml"))
    parser.add_argument("--destination", type=Path, default=Path("checkpoints"))
    parser.add_argument("--set", choices=("inference", "training", "all"), default="inference")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--download", action="store_true", help="Download the release files")
    operation.add_argument("--source-dir", type=Path, help="Copy from an existing checkpoint directory")
    operation.add_argument("--verify", action="store_true", help="Verify existing files without downloading")
    args = parser.parse_args(argv)
    install(args.manifest, args.destination, source_dir=args.source_dir,
            verify_only=args.verify, selection=args.set)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
