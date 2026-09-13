import hashlib

import pytest
import yaml

from task_driven_sr.checkpoints import install


def test_corrupt_checkpoint_never_replaces_a_valid_destination(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "model.pth").write_bytes(b"corrupt")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"files": [{
        "path": "model.pth", "sha256": hashlib.sha256(b"valid").hexdigest(),
        "sets": ["inference"],
    }]}))
    (destination / "model.pth").write_bytes(b"old")
    with pytest.raises(ValueError, match="SHA-256"):
        install(manifest, destination, source_dir=source)
    assert (destination / "model.pth").read_bytes() == b"old"
