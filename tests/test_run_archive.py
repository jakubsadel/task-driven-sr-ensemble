import json

import pytest

from task_driven_sr.training.archive import archive_run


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
        archive = archive_run(run, root)
        assert archive == root / "restore-rlprr" / f"{run_id}__rams-rlprr-seed42"
        assert json.loads((archive / "wandb-run.json").read_text()) == meta
        assert archive_run(run, root) == archive
    (archive / "epochs/001.pth").write_bytes(b"damaged")
    with pytest.raises(OSError, match="Checksum mismatch"):
        archive_run(run, root)
