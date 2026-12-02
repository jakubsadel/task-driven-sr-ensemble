import json
import os

import pytest

from task_driven_sr.training.archive import archive_destination, archive_run, offload_epoch, pending_epochs


def test_archive_keeps_distinct_wandb_runs_and_detects_damaged_weights(tmp_path):
    run = tmp_path / "training"
    (run / "epochs").mkdir(parents=True)
    (run / "config_resolved.yaml").write_text(
        "architecture: rams\nvariant: {name: 01_rlprr}\nstudy: {seed: 42}\n"
    )
    (run / "metrics.jsonl").write_text('{"epoch": 0}\n')
    for name in ("checkpoint_last.pth", "rams_last.pth", "epochs/001.pth"):
        (run / name).write_bytes(b"weights")
    root = tmp_path / "archive"
    for run_id in ("first", "repeat"):
        meta = {"group": "restore-rlprr", "name": "rams-rlprr", "id": run_id}
        (run / "wandb-run.json").write_text(json.dumps(meta))
        if os.name == "posix":
            epoch = run / "epochs/001.pth"
            pending = pending_epochs(archive_destination(run, root))
            offload_epoch(epoch, pending)
            assert epoch.is_symlink() and epoch.resolve() == pending / epoch.name
            assert epoch.read_bytes() == b"weights"
        archive = archive_run(run, root)
        assert archive == root / "restore-rlprr" / f"{run_id}__rams-rlprr-seed42"
        assert json.loads((archive / "wandb-run.json").read_text()) == meta
        if os.name == "posix":
            assert epoch.resolve() == archive / "epochs/001.pth" and not pending.exists()
        assert archive_run(run, root) == archive
    (archive / "epochs/001.pth").write_bytes(b"damaged")
    with pytest.raises(OSError, match="Checksum mismatch"):
        archive_run(run, root)


@pytest.mark.skipif(os.name != "posix", reason="WSL offload uses POSIX symlinks")
def test_offload_preserves_local_weights_when_disk_copy_differs(tmp_path):
    epoch = tmp_path / "001.pth"
    epoch.write_bytes(b"new weights")
    disk = tmp_path / "disk"
    disk.mkdir()
    (disk / epoch.name).write_bytes(b"other weights")
    with pytest.raises(FileExistsError):
        offload_epoch(epoch, disk)
    assert not epoch.is_symlink() and epoch.read_bytes() == b"new weights"


def test_archive_keeps_the_state_after_the_stable_phase(tmp_path):
    run = tmp_path / "training"
    (run / "epochs").mkdir(parents=True)
    (run / "config_resolved.yaml").write_text("architecture: rams\nvariant: {name: 06_full}\nstudy: {seed: 42}\n")
    (run / "metrics.jsonl").write_text('{"epoch": 0}\n')
    for name in ("checkpoint_last.pth", "rams_last.pth", "checkpoint_stable.pth", "rams_stable.pth", "epochs/001.pth"):
        (run / name).write_bytes(name.encode())
    archive = archive_run(run, tmp_path / "archive")
    assert (archive / "checkpoint_stable.pth").read_bytes() == b"checkpoint_stable.pth"
    assert (archive / "rams_stable.pth").read_bytes() == b"rams_stable.pth"
