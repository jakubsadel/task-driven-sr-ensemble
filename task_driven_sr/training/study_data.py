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


@dataclass(frozen=True)
class PlateScene:
    source: str
    directory: Path
    label: str
    hr: str
    frames: tuple[str, ...] = ()
    annotation: Path | None = None


def _exported_scenes(source, root, official, excluded):
    with (root / "manifest.jsonl").open() as manifest:
        for line in manifest:
            row = json.loads(line)
            label, rel = row["label"].upper(), row["scene_relpath"]
            split = _normalize_ufpr_split(row["split"])
            if source == "ufpr_synth":
                # The export contains transcriptions that differ from the
                # original HR annotations. The parent supplies the ground truth.
                if rel not in official or split != official[rel][1]:
                    raise ValueError(f"Synthetic scene {rel} has no matching official UFPR split")
                label = official[rel][0]
            if split != "training" or label in excluded:
                continue
            frames = tuple(row["frame_names"])
            if len(frames) != 9 or frames[4] != row["reference_frame_name"]:
                raise ValueError(f"Expected nine frames with the middle reference in {rel}")
            folder = root / rel
            chars = folder / row["source_annotation_name"] if source == "elp" else None
            yield PlateScene(source, folder, label, row["source_hr_name"], frames, chars)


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


class PlateMixture(Dataset):
    def __init__(self, paths, sources, reference_first, lr_size, hr_size, seed, ukr_degradation=None, **kwargs):
        super().__init__(**kwargs)
        official = read_ufpr_split(Path(paths["ufpr"]).expanduser() / "split.txt")
        excluded = {label for label, split in official.values() if split != "training"}
        self.samples = []
        self.source_lengths = []
        self.source_weights = []
        self.lr_size, self.hr_size = tuple(lr_size), tuple(hr_size)
        self.order = canonical_ref_first_indices(9, 4) if reference_first else list(range(9))
        self.seed = seed
        self.profile = ukr_degradation
        for source, weight in sources.items():
            root = Path(paths[source]).expanduser()
            if source == "ufpr":
                frames = tuple(f"lr-{i:03d}.png" for i in UFPR_REPEAT9)
                scenes = (PlateScene(source, root / rel, label, "hr-003.png", frames)
                          for rel, (label, split) in official.items() if split == "training" and label not in excluded)
            elif source in ("ufpr_synth", "elp"):
                scenes = _exported_scenes(source, root, official, excluded)
            elif source == "ukr" and self.profile is not None:
                scenes = _ukrainian_scenes(root, excluded)
            else:
                raise ValueError(f"Unknown or unconfigured training source {source}")
            start = len(self.samples)
            self.samples.extend(scenes)
            if len(self.samples) == start:
                raise ValueError(f"No eligible training scenes in {root}")
            self.source_lengths.append(len(self.samples) - start)
            self.source_weights.append(weight)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        scene = self.samples[index]
        hr = _read_rgb(scene.directory / scene.hr)
        if scene.source == "ukr":
            frames = _ukrainian_frames(hr, self.lr_size, self.profile, [self.seed, crc32(scene.hr.encode())])
        else:
            frames = [_image_tensor(_read_rgb(scene.directory / name), self.lr_size) for name in scene.frames]
        return Entry(
            name=f"{scene.source}_{scene.directory.name}_{scene.hr}", label=scene.label,
            lrs=torch.stack([frames[i] for i in self.order]), lr_ref=frames[4],
            hr=_image_tensor(hr, self.hr_size), hr_valid_mask=_valid_mask(hr.shape[:2], self.hr_size),
            char_mask=_char_mask(scene.annotation, hr.shape[:2], self.hr_size),
        )
