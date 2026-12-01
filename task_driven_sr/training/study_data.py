"""Plate-disjoint RESTORE training sources on the common nine-frame RGB canvas."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np
import torch
from srforge.data import Entry
from srforge.dataset import Dataset

from .data import (
    UFPR_REPEAT9, _fit, _image_tensor, _normalize_ufpr_split, _read_rgb,
    _valid_mask, canonical_ref_first_indices, read_ufpr_split,
)

REAL_SCENARIOS = {"lrlpr_a": "A", "lrlpr_b": "B"}
LRLPR_SUFFIX = {"A": ".png", "B": ".jpg"}


@dataclass(frozen=True)
class PlateScene:
    source: str
    directory: Path
    label: str
    hr: str
    frames: tuple[str, ...] = ()
    annotation: Path | None = None
    scenario: str = ""
    # (sx, sy, tx, ty) registering a real LRLPR HR3 to its LR3 reference, see lrlpr_registration.
    hr_transform: tuple[float, float, float, float] | None = None


def _exported_scenes(source, root, excluded, *, ufpr_records=None, lrlpr_train=None):
    remaining = set(lrlpr_train) if source == "lrlpr_synth" else set()
    with (root / "manifest.jsonl").open() as manifest:
        for line in manifest:
            row = json.loads(line)
            label, rel = row["label"].strip().upper(), row["scene_relpath"]
            split = _normalize_ufpr_split(row["split"])
            if source == "ufpr_synth" and ufpr_records.get(rel) != (label, split):
                raise ValueError(f"Synthetic scene {rel} disagrees with its resolved UFPR label or split")
            if source == "lrlpr_synth":
                if rel not in remaining or split != "training":
                    raise ValueError(f"Unexpected or duplicate training track in LRLPR synth: {rel}")
                original = lrlpr_train[rel]
                scenario = original["scenario"]
                if (label != original["plate_text"] or row["scenario"] != scenario
                        or row["source_hr_name"] != f"hr-003{LRLPR_SUFFIX[scenario]}"):
                    raise ValueError(f"LRLPR synth label, scenario or HR3 disagrees with the split for {rel}")
                remaining.remove(rel)
            if split != "training" or label in excluded:
                continue
            frames = tuple(row["frame_names"])
            if len(frames) != 9 or len(set(frames)) != 9 or frames[4] != row["reference_frame_name"]:
                raise ValueError(f"Expected nine frames with the middle reference in {rel}")
            folder = root / rel
            chars = folder / row["source_annotation_name"] if source in ("elp", "ukr") else None
            yield PlateScene(source, folder, label, row["source_hr_name"], frames, chars, row.get("scenario", ""))
    if remaining:
        raise ValueError(f"Missing {len(remaining)} training tracks in LRLPR synth")


def _ukrainian_scenes(root, excluded):
    with (root / "restore_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = row["label"].upper()
            if row["split"] != "train" or row["status"] != "ok" or label in excluded:
                continue
            image = root / row["relpath"]
            boxes = image.parent.parent / "labels" / image.with_suffix(".txt").name
            yield PlateScene("ukr", image.parent, label, image.name, annotation=boxes)


def _char_mask(path, shape, canvas):
    h, w = shape
    mask = np.zeros(shape, dtype=np.uint8)
    if path is not None:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            _, x, y, bw, bh = map(float, line.split())
            left, top = max(0, int((x-bw/2)*w)), max(0, int((y-bh/2)*h))
            right, bottom = min(w, int(np.ceil((x+bw/2)*w))), min(h, int(np.ceil((y+bh/2)*h)))
            mask[top:bottom, left:right] = 1
    return torch.from_numpy(_fit(mask, canvas, mask=True)).unsqueeze(0).float()


def _ukrainian_frames(hr, lr_size, profile, seed):
    rng = np.random.default_rng(seed)
    h, w = hr.shape[:2]
    frames = []
    for i in range(9):
        shift = rng.uniform(-profile["translation_hr_pixels"], profile["translation_hr_pixels"], 2)
        if i == 4:
            shift[:] = 0
        affine = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        moved = cv2.warpAffine(hr, affine, (w, h), borderMode=cv2.BORDER_REPLICATE)
        blurred = cv2.GaussianBlur(moved, (0, 0), sigmaX=rng.uniform(*profile["blur_sigma"]))
        small = cv2.resize(blurred, (max(1, w//2), max(1, h//2)), interpolation=cv2.INTER_AREA)
        noisy = np.clip(small + rng.normal(0, rng.uniform(*profile["noise_std"]), small.shape), 0, 255).astype(np.uint8)
        quality = rng.integers(profile["jpeg_quality"][0], profile["jpeg_quality"][1] + 1)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise ValueError("JPEG compression failed for a Ukrainian training frame")
        rgb = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        frames.append(_image_tensor(rgb, lr_size))
    return frames


def _degrade_real_burst(frames, profile, rng):
    """Scene-consistent LR degradation of the xlpsr challenge (blur, contrast, brightness, gamma).

    One base value per scene, jittered per distinct frame. Frames shared by repeated slots stay
    identical. Inputs and outputs are [3, H, W] tensors in [0, 1].
    """
    def draw(name):
        low, high = profile[f"{name}_range"]
        return rng.uniform(low, high)

    def jitter(value, name, low=None, high=None):
        value = value + rng.uniform(-profile[f"{name}_jitter"], profile[f"{name}_jitter"])
        return float(np.clip(value, low if low is not None else -np.inf, high if high is not None else np.inf))

    base = {name: draw(name) for name in ("blur_sigma", "contrast", "brightness", "gamma")}
    degraded = {}
    out = []
    for frame in frames:
        key = id(frame)
        if key not in degraded:
            image = frame.permute(1, 2, 0).numpy().astype(np.float32)
            sigma = jitter(base["blur_sigma"], "blur_sigma", 0.0)
            if sigma > 0:
                size = max(3, int(np.ceil(sigma * 3.0)) * 2 + 1)
                image = cv2.GaussianBlur(image, (size, size), sigma)
            image = (image - 0.5) * jitter(base["contrast"], "contrast", 0.0) + 0.5
            image = np.clip(image * jitter(base["brightness"], "brightness", 0.0), 0.0, 1.0)
            image = np.power(image, jitter(base["gamma"], "gamma", 0.05), dtype=np.float32)
            degraded[key] = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
        out.append(degraded[key])
    return out


class _PlateBursts(Dataset):
    def __init__(self, reference_first, lr_size, hr_size, lr_degradation=None, **kwargs):
        super().__init__(**kwargs)
        # Training-time degradation of real LRLPR LR bursts; None leaves them unchanged.
        self.lr_degradation = dict(lr_degradation) if lr_degradation else None
        self.samples = []
        self.source_lengths = []
        self.source_weights = []
        self.lr_size, self.hr_size = tuple(lr_size), tuple(hr_size)
        self.order = canonical_ref_first_indices(9, 4) if reference_first else list(range(9))

    def _add_source(self, source, weight, scenes):
        start = len(self.samples)
        self.samples.extend(scenes)
        if len(self.samples) == start:
            raise ValueError(f"No eligible scenes for {source}")
        self.source_lengths.append(len(self.samples) - start)
        self.source_weights.append(weight)

    def __len__(self):
        return len(self.samples)

    def _read_frames(self, scene, hr):
        images = {name: _image_tensor(_read_rgb(scene.directory / name), self.lr_size)
                  for name in dict.fromkeys(scene.frames)}
        return [images[name] for name in scene.frames]

    def __getitem__(self, index):
        scene = self.samples[index]
        hr = _read_rgb(scene.directory / scene.hr)
        frames = self._read_frames(scene, hr)
        if self.lr_degradation and scene.source in REAL_SCENARIOS:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            frames = _degrade_real_burst(frames, self.lr_degradation, np.random.default_rng(seed))
        if scene.hr_transform is None:
            target, valid = _image_tensor(hr, self.hr_size), _valid_mask(hr.shape[:2], self.hr_size)
        else:
            from .lrlpr_registration import registered_hr

            warped, mask = registered_hr(hr, scene.hr_transform, self.hr_size)
            target = torch.from_numpy(np.ascontiguousarray(warped)).permute(2, 0, 1).float().div_(255.0)
            valid = torch.from_numpy(mask)[None].float()
        return Entry(
            name=f"{scene.source}_{scene.directory.name}_{scene.hr}", label=scene.label,
            source=scene.source, scenario=scene.scenario,
            lrs=torch.stack([frames[i] for i in self.order]), lr_ref=frames[4],
            hr=target, hr_valid_mask=valid,
            char_mask=_char_mask(scene.annotation, hr.shape[:2], self.hr_size),
        )


def _read_lrlpr_split(path, split):
    selected = {}
    plate_splits = {}
    track_ids = set()
    with Path(path).expanduser().open(newline="") as stream:
        for row in csv.DictReader(stream):
            label = row["plate_text"].strip().upper()
            partition, rel = row["split"], row["scene_relpath"]
            if (not label or rel in track_ids or row["scenario"] not in LRLPR_SUFFIX
                    or partition not in ("train", "val", "test", "excluded_test_overlap")):
                raise ValueError(f"Invalid LRLPR split record: {rel}")
            track_ids.add(rel)
            group = "test" if partition == "excluded_test_overlap" else partition
            if plate_splits.setdefault(label, group) != group:
                raise ValueError(f"Plate {label} occurs in multiple LRLPR splits")
            if partition == split:
                row["plate_text"] = label
                selected[rel] = row
    reserved = {label for label, group in plate_splits.items() if group != "train"}
    return selected, reserved


class LRLPRMixture(_PlateBursts):
    """Real LRLPR tracks and offline synthetic training bursts from the article split."""

    def __init__(self, paths, sources, split, reference_first, lr_size, hr_size, register_hr=True,
                 hr_choice="hr3", **kwargs):
        super().__init__(reference_first, lr_size, hr_size, **kwargs)
        if split not in ("train", "val"):
            raise ValueError("The Stage 2 dataset accepts train or val")
        if hr_choice not in ("hr3", "legible") or (hr_choice == "legible" and (split != "train" or not register_hr)):
            raise ValueError("hr_choice='legible' applies to registered training targets only")
        selected, reserved = _read_lrlpr_split(paths["lrlpr_split"], split)
        registration = None
        key = "lrlpr_registration_legible" if hr_choice == "legible" else "lrlpr_registration"
        if register_hr and paths.get(key):
            from .lrlpr_registration import read_registration

            registration = read_registration(paths[key])
        elif hr_choice == "legible":
            raise ValueError(f"hr_choice='legible' needs paths.{key}")
        for source, weight in sources.items():
            if source in REAL_SCENARIOS:
                scenario = REAL_SCENARIOS[source]
                root = Path(paths["lrlpr"]).expanduser()
                suffix = LRLPR_SUFFIX[scenario]
                hr = f"hr-003{suffix}"
                frames = tuple(f"lr-{i:03}{suffix}" for i in UFPR_REPEAT9)
                rels = [rel for rel, row in selected.items() if row["scenario"] == scenario]
                if registration is not None and (missing := [rel for rel in rels if rel not in registration]):
                    raise ValueError(f"{len(missing)} {source} scenes lack an HR registration, e.g. {missing[0]}")
                scenes = (PlateScene(source, root / rel, selected[rel]["plate_text"],
                                     (registration[rel][0] or hr) if registration else hr, frames, scenario=scenario,
                                     hr_transform=None if registration is None else registration[rel][1])
                          for rel in rels)
            elif split == "train" and source in ("lrlpr_synth", "elp", "ukr"):
                scenes = _exported_scenes(source, Path(paths[source]).expanduser(), reserved, lrlpr_train=selected)
            else:
                raise ValueError(f"Unsupported {split} source: {source}")
            self._add_source(source, weight, scenes)


class PlateMixture(_PlateBursts):
    """Legacy UFPR mixture for archived resolved configs."""

    def __init__(self, paths, sources, reference_first, lr_size, hr_size, seed, ukr_degradation=None, **kwargs):
        super().__init__(reference_first, lr_size, hr_size, **kwargs)
        ufpr_records = read_ufpr_split(Path(paths["ufpr"]).expanduser() / "split.txt",
                                       Path(paths["ufpr_labels"]).expanduser())
        excluded = {label for label, split in ufpr_records.values() if split != "training"}
        self.seed = seed
        self.profile = ukr_degradation
        for source, weight in sources.items():
            root = Path(paths[source]).expanduser()
            if source == "ufpr":
                frames = tuple(f"lr-{i:03d}.png" for i in UFPR_REPEAT9)
                scenes = (PlateScene(source, root / rel, label, "hr-003.png", frames)
                          for rel, (label, split) in ufpr_records.items() if split == "training" and label not in excluded)
            elif source in ("ufpr_synth", "elp"):
                scenes = _exported_scenes(source, root, excluded, ufpr_records=ufpr_records)
            elif source == "ukr" and self.profile is not None:
                scenes = _ukrainian_scenes(root, excluded)
            else:
                raise ValueError(f"Unknown or unconfigured training source {source}")
            self._add_source(source, weight, scenes)

    def _read_frames(self, scene, hr):
        if scene.source == "ukr":
            return _ukrainian_frames(hr, self.lr_size, self.profile, [self.seed, crc32(scene.hr.encode())])
        return super()._read_frames(scene, hr)
