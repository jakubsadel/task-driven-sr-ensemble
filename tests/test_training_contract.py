from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image
from srforge.config import ConfigResolver
from srforge.data import Entry
from srforge.tracking import NullTracker
from srforge.utils.checkpoint import load_checkpoint

from task_driven_sr.training.data import UFPRBurstDataset, UFPR_REPEAT9
from task_driven_sr.training.checkpointing import load_epoch_weights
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


@pytest.fixture
def tiny_parseq(tmp_path: Path) -> FrozenPARSeq:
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
    return FrozenPARSeq(str(weights), **model_kwargs)


def test_frozen_parseq_keeps_eval_and_backpropagates_to_sr(tiny_parseq) -> None:
    recognizer = tiny_parseq
    recognizer.train(True)
    sr = torch.rand(1, 3, 16, 36, requires_grad=True)
    recognizer(prepare_parseq_input(sr)).mean().backward()
    assert not recognizer.training
    assert not recognizer.model.training
    assert all(not parameter.requires_grad for parameter in recognizer.parameters())
    assert sr.grad is not None and torch.count_nonzero(sr.grad) > 0
    assert all(parameter.grad is None for parameter in recognizer.parameters())


def test_parseq_plate_ce_matches_stepwise_gt_prefixes_including_eos(tiny_parseq):
    import torch.nn.functional as F

    sr = torch.rand(2, 3, 64, 144, requires_grad=True)
    labels = ["ABC1D23", "AA1"]
    actual = tiny_parseq.plate_cross_entropy(sr, labels)
    with torch.no_grad():
        images = F.interpolate(sr, (32, 128), mode="bicubic", align_corners=False, antialias=True)
        memory = tiny_parseq.model.encoder(images.clamp(0, 1) * 2 - 1)
        expected = []
        for row, label in enumerate(labels):
            tokens = tiny_parseq.tokenizer.encode([label], sr.device)
            losses = []
            for step in range(len(label) + 1):
                prefix = tokens[:, :step + 1]
                mask = torch.ones(step + 1, step + 1, dtype=torch.bool).triu(1)
                hidden = tiny_parseq.model.decode(prefix, memory[row:row+1], tgt_mask=mask, query_mask=mask)
                losses.append(F.cross_entropy(tiny_parseq.model.head(hidden[:, -1]), tokens[:, step + 1]))
            expected.append(torch.stack(losses).mean())
    torch.testing.assert_close(actual, torch.stack(expected))
    actual.mean().backward()
    assert sr.grad.isfinite().all() and sr.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in tiny_parseq.parameters())


def test_recipes_preserve_masked_rgb_training_objective() -> None:
    # One valid pixel with RGB errors 1, 2, 3. The released recipes summed
    # those errors per valid pixel. The 0.16 raw metric averages the channels.
    sr = torch.tensor([[[[1.0, 9.0]], [[2.0, 9.0]], [[3.0, 9.0]]]])
    sample = Entry(sr=sr, hr=torch.zeros_like(sr), hr_valid_mask=torch.tensor([[[[1.0, 0.0]]]]))
    for recipe in sorted((ROOT / "configs/training").glob("*.yaml")):
        cfg = load_config(str(recipe))
        resolve = ConfigResolver(cfg)
        l1 = next(loss for loss in cfg.loss.params.losses if loss.params.name == "masked_l1")
        scores = resolve(l1)(sample)
        assert scores.as_summary_dict()["raw"]["masked_l1"] == pytest.approx(2.0), recipe.name
        assert scores.total_weighted().item() == pytest.approx(6.0), recipe.name


def test_srforge_rams_epoch_writes_inference_weights_and_resumes(tmp_path: Path, monkeypatch) -> None:
    rlpr_root = tmp_path / "rlpr"
    train_split, validation_split = _rlpr_fixture(rlpr_root)
    paths = _paths_file(tmp_path, rlpr_root, train_split, validation_split)
    overrides = [
        "system.device=cpu",
        "training.epochs=2",
        "training.batch_size=1",
        "training.num_workers=0",
        "training.sanity_check=false",
        "checkpoint_hook.params.archive_epochs=true",
        "checkpoint_hook.params.stable_epochs=1",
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
    uploads = []
    def record_upload(self, path, *, base_path):
        epochs_done = len((Path(base_path) / "metrics.jsonl").read_text().splitlines())
        uploads.append((epochs_done, Path(path).name))
    monkeypatch.setattr(NullTracker, "save_file", record_upload)
    run(cfg)
    output = tmp_path / "outputs" / "rams_image"
    assert (output / "config_resolved.yaml").is_file()
    assert (output / "metrics.jsonl").is_file()
    checkpoint = load_checkpoint(str(output / "checkpoint_last.pth"))
    assert checkpoint.epoch == 1
    assert checkpoint.runner_state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(5.0e-5)
    state = torch.load(output / "rams_last.pth", map_location="cpu", weights_only=True)
    assert state and all(not key.startswith("sr.") for key in state)
    assert sorted(p.name for p in (output / "epochs").iterdir()) == ["001.pth", "002.pth"]
    torch.testing.assert_close(load_epoch_weights(output / "epochs/002.pth"), state, rtol=0, atol=0)
    assert sorted(uploads) == [(2, name) for name in ("checkpoint_best.pth", "checkpoint_last.pth",
                                                     "checkpoint_stable.pth", "rams_best.pth", "rams_last.pth",
                                                     "rams_stable.pth")]
    # The state after the stable phase (here 1 epoch) stays for a branch with a longer one.
    assert load_checkpoint(str(output / "checkpoint_stable.pth")).epoch == 0
    torch.testing.assert_close(torch.load(output / "rams_stable.pth", map_location="cpu", weights_only=True),
                               load_epoch_weights(output / "epochs/001.pth"), rtol=0, atol=0)

    # An archived 0.15.2 recipe must keep the same objective across resume.
    archived = OmegaConf.load(output / "config_resolved.yaml")
    archived.loss._target = "srforge.loss.LossCombiner"
    masked_l1 = next(loss for loss in archived.loss.params.losses if loss.params.name == "masked_l1")
    masked_l1._target = "srforge.loss.metrics.L1"
    masked_l1.params.weight = 1.0
    archived_path = tmp_path / "legacy.yaml"
    OmegaConf.save(archived, archived_path)
    resumed_output = tmp_path / "resumed"
    resumed_cfg = load_config(str(archived_path), overrides=["training.epochs=3", f"output_dir={resumed_output}"])
    run(resumed_cfg, resume=str(output / "checkpoint_last.pth"))
    assert load_checkpoint(str(output / "checkpoint_last.pth")).epoch == 1
    resumed_checkpoint = load_checkpoint(str(resumed_output / "checkpoint_last.pth"))
    assert resumed_checkpoint.epoch == 2

    torch.manual_seed(123)
    uninterrupted_cfg = load_config(
        str(ROOT / "configs/training/rams_image.yaml"), str(paths),
        [*overrides, "training.epochs=3", f"output_dir={tmp_path / 'uninterrupted'}"],
    )
    run(uninterrupted_cfg)
    uninterrupted_checkpoint = load_checkpoint(str(tmp_path / "uninterrupted" / "checkpoint_last.pth"))
    assert resumed_checkpoint.lr_scheduler_state == uninterrupted_checkpoint.lr_scheduler_state
    resumed_optimizer = resumed_checkpoint.runner_state["optimizer"]
    uninterrupted_optimizer = uninterrupted_checkpoint.runner_state["optimizer"]
    assert resumed_optimizer["param_groups"][0]["lr"] == uninterrupted_optimizer["param_groups"][0]["lr"]
    assert resumed_optimizer["param_groups"][0]["lr"] == pytest.approx(2.5e-5)
    resumed_weights = torch.load(resumed_output / "rams_last.pth", map_location="cpu", weights_only=True)
    uninterrupted_weights = torch.load(tmp_path / "uninterrupted/rams_last.pth", map_location="cpu", weights_only=True)
    torch.testing.assert_close(resumed_weights, uninterrupted_weights, rtol=0, atol=0)
