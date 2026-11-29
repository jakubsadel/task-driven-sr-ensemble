import json
from pathlib import Path

from task_driven_sr.training.data import UFPRBurstDataset
from task_driven_sr.training.study import StudySampler
from task_driven_sr.training.study_data import PlateMixture
from task_driven_sr.training.train import load_config


CONFIG = Path(__file__).resolve().parents[1] / "configs/restore/train.yaml"


def test_restore_matrix_uses_shared_update_budgets_and_matching_stage_one_weights():
    real = {"ufpr"}
    pair = real | {"ufpr_synth"}
    full = pair | {"elp", "ukr"}
    variants = {
        "01_rlprr": set(), "02_real_scratch": real, "03_real_pretrained": real,
        "04_real_synth": pair, "05_full": full, "06_full_no_ce": full,
        "07_full_scratch": full,
    }
    destinations = set()
    for model in ("rams", "sbfburst", "fastmagnat"):
        for variant, sources in variants.items():
            cfg = load_config(str(CONFIG), overrides=[f"model={model}", f"variant={variant}"])
            destination = Path(cfg.output_dir)
            destinations.add(destination)
            assert cfg.model.params.architecture == model
            assert cfg.training.batch_size * cfg.training_runner.params.gradient_accumulation_steps == 16
            assert list(cfg.study.lr_size) == [32, 72] and list(cfg.study.hr_size) == [64, 144]
            if variant == "01_rlprr":
                assert cfg.model.params.weights_path is None
                assert cfg.training.epochs == 100 and cfg.training.updates_per_epoch == 11
                stage_one_weights = destination / f"{model}_last.pth"
                continue
            assert set(cfg.dataset.training.params.sources) == sources
            assert set(cfg.data.source_weights.values()) == {1}
            assert cfg.dataset.validation.params.split == "validation"
            assert cfg.dataset.validation.params.label_manifest == cfg.dataset.training.params.paths.ufpr_labels
            assert cfg.checkpoint_hook.params.plate_selection
            assert cfg.parseq_ce.params.weight == (0.0 if variant == "06_full_no_ce" else 0.02)
            assert cfg.training.updates_per_epoch == 220
            if variant.endswith("_scratch"):
                assert cfg.model.params.weights_path is None
                primary = cfg.checkpoint_hook.params.primary_epochs
                assert primary == 50 and (cfg.training.epochs - primary) * 220 == 1100
            else:
                assert Path(cfg.model.params.weights_path) == stage_one_weights
                assert cfg.training.epochs == 50
    assert len(destinations) == 21


def test_ufpr_uses_resolved_labels_for_supervision_validation_and_split_isolation(tmp_path):
    real, synth = tmp_path / "real", tmp_path / "synth"
    real.mkdir()
    synth.mkdir()
    scenes = [
        ("plate-1", "BDI4251", "BCI4251", "training"),
        ("plate-2", "AAA1111", "AAA1112", "training"),
        ("plate-3", "AAA1113", "AAA1112", "validation"),
        ("plate-4", "BBB2221", "BBB2222", "training"),
        ("plate-5", "BBB2223", "BBB2222", "testing"),
    ]
    split_file = real / "split.txt"
    manifest = synth / "hr_selection.csv"
    with (synth / "manifest.jsonl").open("w") as export, split_file.open("w") as official, manifest.open("w") as gt:
        gt.write("entry_name,label,resolved_label\n")
        for name, original, resolved, split in scenes:
            rel = f"1920_1080/brazilian/{name}"
            official.write(f"./{rel};{original};{split}\n")
            gt.write(f"{rel.replace('/', '_')},{original},{resolved}\n")
            row = dict(scene_relpath=rel, label=resolved, split=split, source_hr_name="hr.png",
                       frame_names=list("123456789"), reference_frame_name="5")
            export.write(json.dumps(row) + "\n")
    dataset = PlateMixture({"ufpr": real, "ufpr_synth": synth, "ufpr_labels": manifest}, {"ufpr": 1, "ufpr_synth": 1},
                           False, (32, 72), (64, 144), 42)
    assert [(s.source, s.label) for s in dataset.samples] == [("ufpr", "BCI4251"), ("ufpr_synth", "BCI4251")]
    scene = real / "1920_1080/brazilian/plate-3"
    scene.mkdir(parents=True)
    for name in ["hr-003.png", *(f"lr-{i:03}.png" for i in range(1, 6))]:
        (scene / name).touch()
    validation = UFPRBurstDataset(str(real), str(split_file), "validation", label_manifest=manifest,
                                  resolutions=["1920_1080"], layouts=["brazilian"])
    assert [(path, label) for _, path, label in validation.samples] == [("1920_1080/brazilian/plate-3", "AAA1112")]


def test_study_sampler_replays_epoch_order_and_exact_source_quotas():
    class Sources:
        source_lengths = [2, 5]
        source_weights = [1, 1]

        def __len__(self):
            return sum(self.source_lengths)

    sampler = StudySampler(Sources(), draws=16, seed=42)
    first = list(sampler)
    sampler.set_epoch(1)
    second = list(sampler)
    assert second != first
    assert len(second) == 16 and sum(index < 2 for index in second) == 8
    assert set(second) == set(range(7))
    replay = StudySampler(Sources(), draws=16, seed=42)
    replay.set_epoch(1)
    assert list(replay) == second
