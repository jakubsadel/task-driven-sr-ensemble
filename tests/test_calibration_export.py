import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.calibration import prepare_synth_cer as calibration


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_holdout_replays_original_order_and_detects_plate_overlap(tmp_path):
    paths = calibration.HOLDOUT.read_text().splitlines()
    rows = [dict(scene_relpath=path, scenario=path.split("/")[1][-1], plate_text=f"P{i:06}",
                 split="train", prior_diagnostic="False") for i, path in enumerate(paths)]
    split = tmp_path / "splits/v1/lrlpr.csv"
    pilot = tmp_path / "pilot/new/samples.csv"
    write_rows(split, rows[::-1])
    write_rows(pilot, [{"plate_text": "UNRELATED"}])
    selected = calibration.select_tracks(tmp_path, "holdout")
    # Digest of the ordered scene IDs in the original seed-46 v5 export.
    ordered = "".join(row["scene_relpath"] + "\n" for row in selected)
    assert hashlib.sha256(ordered.encode()).hexdigest() == "a04ba975644e407c160d4d0111842e9538aac6cb52c36f6ed4a047f4c4fdb7b7"

    write_rows(pilot, [{"plate_text": rows[0]["plate_text"]}])
    with pytest.raises(ValueError, match="samples.csv.*P000000"):
        calibration.select_tracks(tmp_path, "holdout")
    pilot.unlink()
    duplicate_plate = dict(rows[0], scene_relpath="test/another_track", split="test")
    write_rows(split, [*rows, duplicate_plate])
    with pytest.raises(ValueError, match="non-training plates.*P000000"):
        calibration.select_tracks(tmp_path, "holdout")


def test_diagnostic_requires_full_training_cohort(tmp_path):
    rows = [dict(scene_relpath=f"{scenario}/{i}", scenario=scenario, split="train", prior_diagnostic="True")
            for scenario in ("A", "B") for i in range(256)]
    split = tmp_path / "splits/v1/lrlpr.csv"
    write_rows(split, rows[:-1])
    with pytest.raises(ValueError, match="256 distinct training tracks"):
        calibration.select_tracks(tmp_path, "diagnostic")
    rows[-1]["split"] = "val"
    write_rows(split, rows)
    with pytest.raises(ValueError, match="256 distinct training tracks"):
        calibration.select_tracks(tmp_path, "diagnostic")


def test_failed_frame_write_aborts_export(tmp_path, monkeypatch):
    folder = tmp_path / "track_00001"
    folder.mkdir()
    frame = np.zeros((12, 24, 3), dtype=np.uint8)
    for name in ("hr-003", *(f"lr-{i:03}" for i in range(1, 6))):
        assert cv2.imwrite(str(folder / f"{name}.png"), frame)
    row = dict(scenario="A", scene_relpath=folder.name, plate_text="ABC1234")
    monkeypatch.setattr(calibration, "select_tracks", lambda study, which: [row])
    imwrite = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda path, img: Path(path).stem != "lr-002" and imwrite(path, img))
    profiles = Path(__file__).resolve().parents[1] / "configs/synthesis/lrlpr-v5.yaml"
    destination = tmp_path / "run/inputs"
    with pytest.raises(OSError, match=r"lr-002\.png"):
        calibration.prepare(tmp_path, tmp_path, profiles, "v5", "diagnostic", destination)
    assert list(destination.parent.iterdir()) == []
