import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from srforge.data import Entry

from task_driven_sr.training.data import UFPRBurstDataset
from task_driven_sr.training.study import StudySampler
from task_driven_sr.training.study_data import LRLPRMixture, PlateMixture
from task_driven_sr.training import study_ocr
from task_driven_sr.training.study_metrics import PlateImageQuality, image_quality_metrics
from task_driven_sr.training.train import load_config


CONFIG = Path(__file__).resolve().parents[1] / "configs/restore/train.yaml"


def test_restore_matrix_uses_shared_update_budgets_and_matching_stage_one_weights():
    # Stage 2: effective batch 32, 100 epochs x 320 updates for every variant, the controls included,
    # constant LR for 80 epochs and a linear decay to 1e-6 in epochs 81-100. Stage 1 (RLPRR) as run.
    a = {"lrlpr_a": 100}
    full = {"lrlpr_a": 20, "lrlpr_b": 20, "lrlpr_synth": 40, "elp": 5, "ukr": 15}
    variants = {
        "01_rlprr": {}, "02_a_real_scratch": a, "03_a_real_pretrained": a,
        "04_ab_real": {"lrlpr_a": 50, "lrlpr_b": 50},
        "05_real_synth": {"lrlpr_a": 25, "lrlpr_b": 25, "lrlpr_synth": 50},
        "06_full": full, "07_full_no_ce": full, "08_full_scratch": full,
    }
    destinations = set()
    for model in ("rams", "sbfburst", "fastmagnat"):
        for variant, sources in variants.items():
            cfg = load_config(str(CONFIG), overrides=[f"model={model}", f"variant={variant}"])
            destination = Path(cfg.output_dir)
            destinations.add(destination)
            assert cfg.model.params.architecture == model
            assert cfg.model.io.outputs == "sr"
            effective = cfg.training.batch_size * cfg.training_runner.params.gradient_accumulation_steps
            assert list(cfg.study.lr_size) == [32, 72] and list(cfg.study.hr_size) == [64, 144]
            assert "primary_epochs" not in cfg.checkpoint_hook.params
            if variant == "01_rlprr":
                assert effective == 16 and "lr_scheduler" not in cfg
                assert cfg.checkpoint_hook.params.get("stable_epochs") is None
                assert cfg.model.params.weights_path is None
                assert cfg.training.epochs == 100 and cfg.training.updates_per_epoch == 11
                stage_one_weights = destination / f"{model}_last.pth"
                continue
            assert effective == 32
            assert cfg.training.epochs == 100 and cfg.training.updates_per_epoch == 320
            assert cfg.lr_scheduler._target == "task_driven_sr.training.schedules.StableDecayLR"
            assert dict(cfg.lr_scheduler.params) == {
                "optimizer": "%{optimizer}", "stable_epochs": 80, "total_epochs": 100, "final_lr": 1e-6}
            assert cfg.trainer.params.lr_scheduler == "%{lr_scheduler}"
            assert cfg.checkpoint_hook.params.stable_epochs == 80
            draws = cfg.training.updates_per_epoch * cfg.study.effective_batch
            assert all(draws * weight % sum(sources.values()) == 0 for weight in sources.values())
            assert cfg.dataset.training.params.sources == sources
            assert cfg.dataset.training.params.split == "train"
            assert cfg.dataset.validation.params.split == "val"
            assert cfg.dataset.validation.params.sources == {"lrlpr_a": 1, "lrlpr_b": 1}
            assert cfg.dataset.validation.params.paths.lrlpr_split == cfg.dataset.training.params.paths.lrlpr_split
            assert cfg.checkpoint_hook.params.plate_selection
            control = variant == "07_full_no_ce"
            ocr_weight = {"rams": 0.002, "sbfburst": 0.002, "fastmagnat": 0.003}[model]
            assert cfg.parseq_ce.params.weight == (0.0 if control else ocr_weight)
            assert cfg.parseq_ce.io.inputs == {"sr": "sr", "label": "label"}
            assert cfg.loss.params.schedule == {0: "%{image_loss}", 5: "%{image_loss}" if control else "%{ocr_loss}"}
            if variant.endswith("_scratch"):
                assert cfg.model.params.weights_path is None
            else:
                assert Path(cfg.model.params.weights_path) == stage_one_weights
    assert len(destinations) == 24


def test_stage_two_excludes_reserved_plates_and_checks_synthetic_parent(tmp_path):
    split = tmp_path / "lrlpr.csv"
    split.write_text("scene_relpath,scenario,plate_text,split\n"
                     "track_a,A,TRAIN01,train\ntrack_b,B,VALID02,val\ntest_b,B,TEST003,test\n")
    paths = {"lrlpr_split": split, "lrlpr": tmp_path}
    base = dict(split="train", reference_first=False, lr_size=(32, 72), hr_size=(64, 144))
    synth = dict(split="train", label="TRAIN01", scene_relpath="track_a", scenario="A", source_hr_name="hr-003.png",
                 frame_names=list("123456789"), reference_frame_name="5")
    for source in ("lrlpr_synth", "elp", "ukr"):
        paths[source] = tmp_path / source
        paths[source].mkdir()
        rows = [synth] if source == "lrlpr_synth" else [
            dict(synth, scene_relpath=f"scene{i}", label=label, source_annotation_name="boxes.txt")
            for i, label in enumerate(("TRAIN04", "VALID02", "TEST003"))]
        (paths[source] / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    weights = {"lrlpr_a": 25, "lrlpr_synth": 50, "elp": 10, "ukr": 15}
    ds = LRLPRMixture(paths, weights, **base)
    assert [(s.source, s.label) for s in ds.samples] == [
        ("lrlpr_a", "TRAIN01"), ("lrlpr_synth", "TRAIN01"), ("elp", "TRAIN04"), ("ukr", "TRAIN04")]
    assert ds.samples[-1].annotation == paths["ukr"] / "scene0/boxes.txt"
    assert ds.samples[0].frames[4] == "lr-003.png"
    val = LRLPRMixture(paths, {"lrlpr_b": 1}, **(base | {"split": "val"}))
    assert [(s.scenario, s.label, s.hr) for s in val.samples] == [("B", "VALID02", "hr-003.jpg")]
    (paths["lrlpr_synth"] / "manifest.jsonl").write_text(json.dumps(dict(synth, label="VALID02")))
    with pytest.raises(ValueError, match="disagrees"):
        LRLPRMixture(paths, weights, **base)


def test_stage_two_ocr_groups_mixed_batches_before_macro_exact_and_corpus_cer(monkeypatch):
    # The reader always returns "A". The batches have different sizes and scenario membership.
    reader = SimpleNamespace(config=SimpleNamespace(alphabet="A_", pad_char="_"),
                             predict_probabilities=lambda images: [np.array([[1., 0.]])] * len(images))
    monkeypatch.setattr(study_ocr, "FastPlateONNXPredictor", lambda *args, **kwargs: reader)
    metric = study_ocr.ScenarioPlateOCR(".", name="plate_ocr", weight=0)
    def score(labels, scenarios):
        return metric(Entry(sr=torch.zeros(len(labels), 3, 4, 8), label=labels, scenario=scenarios))
    scores = score(["A", "AB"], ["B", "A"])
    scores.add_scores(score(["B"], ["A"]))
    result = study_ocr.scenario_plate_metrics(scores["plate_ocr"].as_raw())
    assert result == pytest.approx({
        "plate_exact_match_A": 0, "plate_exact_match_B": 1, "plate_exact_match": 0.5,
        "cer_A": 2 / 3, "cer_B": 0, "cer": 0.5,
        # Challenge score: "A" for "AB" earns 2 of 4 (the missing B abstains), "A" for "B" loses 1 of 2.
        "challenge_score_A": 1 / 6, "challenge_score_B": 1, "challenge_score": 3 / 8})


def test_image_quality_ignores_padding_and_weights_each_scene_once(monkeypatch):
    import lpips
    from functools import partial

    # Run the LPIPS pipeline in offline CI without fetching ImageNet backbone weights.
    monkeypatch.setattr(lpips, "LPIPS", partial(lpips.LPIPS, pnet_rand=True, verbose=False))
    metric = PlateImageQuality(device="cpu", name="image_quality", weight=0)
    hr = torch.full((3, 3, 48, 80), 0.5)
    mask = torch.zeros(3, 1, 48, 80)
    mask[:, :, 8:40] = 1
    sr = hr.clone()
    sr[1:] += 0.25
    entry = Entry(sr=sr, hr=hr, mask=mask, scenario=["A", "B", "B"])
    before = image_quality_metrics(metric(entry)["image_quality"].as_raw())
    entry.sr = torch.where(mask.bool(), sr, torch.ones_like(sr))
    after = image_quality_metrics(metric(entry)["image_quality"].as_raw())
    assert after == pytest.approx(before)
    assert after["psnr_A"] == pytest.approx(120)
    assert after["psnr_B"] == pytest.approx(-20 * np.log10(0.25))
    assert after["ssim_A"] == pytest.approx(1) and after["ssim_B"] < 1
    assert after["lpips_A"] == pytest.approx(0) and after["lpips_B"] > 0
    for name in ("psnr", "ssim", "lpips"):
        assert after[name] == pytest.approx((after[f"{name}_A"] + 2 * after[f"{name}_B"]) / 3)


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


def test_ablation_table_reports_the_last_epoch_and_the_best_of_all():
    from task_driven_sr.training import ablation_table

    def row(step, exact, cer):
        values = {key: 0.0 for key in ablation_table.KEYS} | {"plate_exact_match": exact, "cer": cer}
        return {"_step": step, **{f"validation/{key}": value for key, value in values.items()}}

    history = [row(0, 0.1, 0.5), row(1, 0.4, 0.3), row(2, 0.3, 0.2)]
    run = SimpleNamespace(scan_history=lambda keys: history,
                          config={"architecture": "rams", "variant": {"name": "02_a_real_scratch"},
                                  "training": {"epochs": 3}})
    record = ablation_table.run_record(run)
    assert (record["done"], record["total"], record["reported"], record["best_epoch"]) == (3, 3, 2, 1)
    assert "at their last epoch" in ablation_table.render([record | {"run": SimpleNamespace(
        name="rams-02", id="x", state="finished", created_at="1")}]).split("\n")[0]
