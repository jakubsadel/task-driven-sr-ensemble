from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from srforge.utils.checkpoint import load_checkpoint

from task_driven_sr.training.data import UFPRBurstDataset, UFPR_REPEAT9
from task_driven_sr.training.model import prepare_parseq_input
from task_driven_sr.training.parseq import FrozenPARSeq
from task_driven_sr.training.train import load_config, run


ROOT = Path(__file__).parents[1]


def _image(path: Path, size: tuple[int, int], value: int = 96) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[0], size[1], 3), value, dtype=np.uint8)).save(path)


def _rlpr_fixture(root: Path) -> tuple[Path, Path]:
    scene = root / "sample_001"
    for frame_id in range(12, 21):
        _image(scene / "Plate_crop" / f"{frame_id:02d}.png", (8, 18), value=frame_id * 5)
    _image(scene / "Pseudo_GT.png", (32, 72), value=128)
    train_split = root / "train.txt"
    validation_split = root / "validation.txt"
    train_split.write_text("sample_001\n", encoding="utf-8")
    validation_split.write_text("sample_001\n", encoding="utf-8")
    return train_split, validation_split


def _paths_file(tmp_path: Path, rlpr_root: Path, train_split: Path, validation_split: Path) -> Path:
    path = tmp_path / "paths.local.yaml"
    path.write_text(
        f"""output_root: {tmp_path / 'outputs'}
rlpr:
  root: {rlpr_root}
  train_split: {train_split}
  validation_split: {validation_split}
ufpr:
  root: {tmp_path / 'ufpr'}
  split_file: {tmp_path / 'ufpr/split.txt'}
checkpoints:
  pwc: {ROOT / 'checkpoints/pwc/pwcnet-network-default.pth'}
  parseq: {ROOT / 'checkpoints/parseq/parseq-bb5792a6.pt'}
warm_start:
  rams: unused
  sbfburst: unused
tracking:
  enabled: false
  project: YOUR_WANDB_PROJECT
""",
        encoding="utf-8",
    )
    return path


def test_ufpr_repeat_and_reference_first_contract(tmp_path: Path) -> None:
    root = tmp_path / "ufpr"
    scene = root / "1920_1080" / "brazilian" / "plate-001"
    for frame_id in range(1, 6):
        _image(scene / f"lr-{frame_id:03d}.png", (8, 18), value=frame_id * 20)
    _image(scene / "hr-003.png", (16, 36), value=120)
    testing_scene = root / "1920_1080" / "brazilian" / "plate-002"
    for frame_id in range(1, 6):
        _image(testing_scene / f"lr-{frame_id:03d}.png", (8, 18), value=frame_id * 20)
    _image(testing_scene / "hr-003.png", (16, 36), value=120)
    split_file = root / "split.txt"
    split_file.write_text(
        "1920_1080/brazilian/plate-001;ABC1D23;training\n"
        "1920_1080/brazilian/plate-002;TEST123;testing\n",
        encoding="utf-8",
    )

    acquisition = UFPRBurstDataset(
        str(root), str(split_file), "train", resolutions=["1920_1080"], layouts=["brazilian"],
        lr_size=(8, 18), reference_first=False,
    )[0]
    canonical = UFPRBurstDataset(
        str(root), str(split_file), "train", resolutions=["1920_1080"], layouts=["brazilian"],
        lr_size=(8, 18), reference_first=True,
    )[0]
    assert acquisition.frame_ids.tolist() == list(UFPR_REPEAT9)
    assert len(UFPRBurstDataset(
        str(root), str(split_file), "train", resolutions=["1920_1080"], layouts=["brazilian"],
        lr_size=(8, 18), reference_first=False,
    )) == 1
    assert acquisition.lr_ref_index == 4
    assert canonical.frame_ids.tolist() == [3, 2, 4, 2, 4, 1, 5, 1, 5]
    assert canonical.lr_ref_index == 0
    assert canonical.label == "ABC1D23"
    invalid_split = root / "invalid_split.txt"
    invalid_split.write_text("1920_1080/brazilian/plate-001;;training\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"invalid_split\.txt:1.*path;TEXT;split"):
        UFPRBurstDataset(
            str(root), str(invalid_split), "train", resolutions=["1920_1080"], layouts=["brazilian"],
            lr_size=(8, 18), reference_first=False,
        )


def test_frozen_parseq_keeps_eval_and_backpropagates_to_sr(tmp_path: Path) -> None:
    from task_driven_sr.training.parseq import PARSeq

    model_kwargs = {
        "max_label_length": 7,
        "img_size": (32, 128),
        "patch_size": (8, 16),
        "embed_dim": 24,
        "enc_num_heads": 3,
        "enc_mlp_ratio": 2,
        "enc_depth": 1,
        "dec_num_heads": 3,
        "dec_mlp_ratio": 2,
        "dec_depth": 1,
        "decode_ar": False,
        "refine_iters": 0,
    }
    weights = tmp_path / "tiny_parseq.pth"
    torch.save(PARSeq(**model_kwargs).state_dict(), weights)
    recognizer = FrozenPARSeq(str(weights), **model_kwargs)
    recognizer.train(True)
    sr = torch.rand(1, 3, 16, 36, requires_grad=True)
    recognizer(prepare_parseq_input(sr)).mean().backward()
    assert not recognizer.training
    assert not recognizer.model.training
    assert all(not parameter.requires_grad for parameter in recognizer.parameters())
    assert sr.grad is not None and torch.count_nonzero(sr.grad) > 0
    assert all(parameter.grad is None for parameter in recognizer.parameters())


def test_srforge_rams_epoch_writes_inference_weights_and_resumes(tmp_path: Path) -> None:
    rlpr_root = tmp_path / "rlpr"
    train_split, validation_split = _rlpr_fixture(rlpr_root)
    paths = _paths_file(tmp_path, rlpr_root, train_split, validation_split)
    overrides = [
        "system.device=cpu",
        "training.epochs=1",
        "training.batch_size=1",
        "training.num_workers=0",
        "training.sanity_check=false",
        "model.params.align_rams=false",
        "model.params.pwc_weights_path=null",
        "model.params.rams_blocks=0",
        "lr_scheduler.params.patience=0",
        "lr_scheduler.params.threshold=0.99",
        "dataset.training.params.lr_size=[8,18]",
        "dataset.training.params.hr_size=[16,36]",
        "dataset.validation.params.lr_size=[8,18]",
        "dataset.validation.params.hr_size=[16,36]",
    ]
    torch.manual_seed(123)
    cfg = load_config(str(ROOT / "configs/training/rams_image.yaml"), str(paths), overrides)
    run(cfg)
    output = tmp_path / "outputs" / "rams_image"
    assert (output / "config_resolved.yaml").is_file()
    assert (output / "metrics.jsonl").is_file()
    assert load_checkpoint(str(output / "checkpoint_last.pth")).epoch == 0
    state = torch.load(output / "rams_last.pth", map_location="cpu", weights_only=True)
    assert state and all(not key.startswith("sr.") for key in state)

    resumed_cfg = load_config(
        str(ROOT / "configs/training/rams_image.yaml"), str(paths), [*overrides, "training.epochs=2"],
    )
    run(resumed_cfg, resume=str(output / "checkpoint_last.pth"))
    resumed_checkpoint = load_checkpoint(str(output / "checkpoint_last.pth"))
    assert resumed_checkpoint.epoch == 1

    torch.manual_seed(123)
    uninterrupted_cfg = load_config(
        str(ROOT / "configs/training/rams_image.yaml"), str(paths),
        [*overrides, "training.epochs=2", f"output_dir={tmp_path / 'uninterrupted'}"],
    )
    run(uninterrupted_cfg)
    uninterrupted_checkpoint = load_checkpoint(str(tmp_path / "uninterrupted" / "checkpoint_last.pth"))
    assert resumed_checkpoint.lr_scheduler_state == uninterrupted_checkpoint.lr_scheduler_state
    resumed_optimizer = resumed_checkpoint.runner_state["optimizer"]
    uninterrupted_optimizer = uninterrupted_checkpoint.runner_state["optimizer"]
    assert resumed_optimizer["param_groups"][0]["lr"] == uninterrupted_optimizer["param_groups"][0]["lr"]
    assert resumed_optimizer["param_groups"][0]["lr"] == pytest.approx(5.0e-5)
