from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch

from srforge.data import Entry
from srforge.dataset import Dataset


UFPR_REPEAT9 = (1, 1, 2, 2, 3, 4, 4, 5, 5)


def canonical_ref_first_indices(length: int, ref_index: int) -> list[int]:
    if length < 1 or not 0 <= ref_index < length:
        raise ValueError(f"Invalid burst length/reference: {length}/{ref_index}")
    order = [ref_index]
    distance = 1
    while len(order) < length:
        if ref_index - distance >= 0:
            order.append(ref_index - distance)
        if ref_index + distance < length:
            order.append(ref_index + distance)
        distance += 1
    return order


def _clean_lines(path: Path) -> Iterable[str]:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            yield line


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _fit(image: np.ndarray, size: tuple[int, int], *, mask: bool = False) -> np.ndarray:
    target_h, target_w = size
    height, width = image.shape[:2]
    scale = min(target_h / height, target_w / width)
    resized_h = max(1, min(target_h, round(height * scale)))
    resized_w = max(1, min(target_w, round(width * scale)))
    interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_CUBIC
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)
    top = (target_h - resized_h) // 2
    bottom = target_h - resized_h - top
    left = (target_w - resized_w) // 2
    right = target_w - resized_w - left
    border = cv2.BORDER_CONSTANT if mask else cv2.BORDER_REPLICATE
    return cv2.copyMakeBorder(resized, top, bottom, left, right, border, value=0)


def _image_tensor(image: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    fitted = _fit(image, size)
    return torch.from_numpy(np.ascontiguousarray(fitted)).permute(2, 0, 1).float().div_(255.0)


def _valid_mask(source_hw: tuple[int, int], size: tuple[int, int]) -> torch.Tensor:
    fitted = _fit(np.ones(source_hw, dtype=np.float32), size, mask=True)
    return torch.from_numpy(np.ascontiguousarray(fitted))[None].float()


def _nonblack_mask(image: np.ndarray, size: tuple[int, int], threshold: int = 8) -> torch.Tensor:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    nonblack = (gray > threshold).astype(np.float32)
    nonblack = cv2.morphologyEx(nonblack, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fitted = _fit(nonblack, size, mask=True)
    return torch.from_numpy(np.ascontiguousarray(fitted))[None].float()


class RLPRBurstDataset(Dataset):
    """RLPR x4 crops adapted to nine RGB frames and a ×2 target."""

    def __init__(
        self,
        root: str,
        split_file: str,
        *,
        frame_ids: Sequence[int] = (12, 13, 14, 15, 16, 17, 18, 19, 20),
        reference_frame: int = 16,
        lr_size: Sequence[int] = (32, 72),
        hr_size: Sequence[int] = (64, 144),
        reference_first: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.root = Path(root).expanduser()
        self.split_file = Path(split_file).expanduser()
        self.frame_ids = tuple(map(int, frame_ids))
        self.reference_frame = int(reference_frame)
        self.lr_size = tuple(map(int, lr_size))
        self.hr_size = tuple(map(int, hr_size))
        self.reference_first = bool(reference_first)
        if len(self.frame_ids) != 9 or self.reference_frame not in self.frame_ids:
            raise ValueError("RLPR training requires nine frames containing the reference frame")
        if not self.root.is_dir():
            raise FileNotFoundError(f"RLPR root does not exist: {self.root}")
        if not self.split_file.is_file():
            raise FileNotFoundError(f"RLPR split file does not exist: {self.split_file}")
        allowed = set(_clean_lines(self.split_file))
        self.scenes = [
            path for path in sorted(self.root.glob("sample_*"))
            if path.is_dir() and path.name in allowed and self._complete(path)
        ]
        if not self.scenes:
            raise ValueError(f"No complete RLPR samples selected by {self.split_file}")

    def _complete(self, scene: Path) -> bool:
        return (scene / "Pseudo_GT.png").is_file() and all(
            (scene / "Plate_crop" / f"{frame_id:02d}.png").is_file() for frame_id in self.frame_ids
        )

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> Entry:
        scene = self.scenes[index]
        frame_ids = list(self.frame_ids)
        lrs = torch.stack([
            _image_tensor(_read_rgb(scene / "Plate_crop" / f"{frame_id:02d}.png"), self.lr_size)
            for frame_id in frame_ids
        ])
        ref_index = frame_ids.index(self.reference_frame)
        if self.reference_first:
            order = canonical_ref_first_indices(len(frame_ids), ref_index)
            lrs = lrs[order]
            frame_ids = [frame_ids[item] for item in order]
            ref_index = 0
        hr_x4 = _read_rgb(scene / "Pseudo_GT.png")
        hr_x2 = cv2.resize(
            hr_x4,
            (max(1, hr_x4.shape[1] // 2), max(1, hr_x4.shape[0] // 2)),
            interpolation=cv2.INTER_AREA,
        )
        return Entry(
            name=scene.name,
            lrs=lrs,
            lr_ref=lrs[ref_index],
            lr_ref_index=ref_index,
            frame_ids=torch.tensor(frame_ids),
            hr=_image_tensor(hr_x2, self.hr_size),
            hr_valid_mask=_nonblack_mask(hr_x2, self.hr_size),
        )


def _normalize_ufpr_split(value: str) -> str:
    aliases = {
        "train": "training", "training": "training",
        "val": "validation", "valid": "validation", "validation": "validation",
        "test": "testing", "testing": "testing",
    }
    try:
        return aliases[value.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported UFPR split: {value}") from exc


def read_ufpr_split(split_file: Path, label_manifest: Path | None = None) -> dict[str, tuple[str, str]]:
    """Read official scene assignments, optionally applying the XLPSR resolved transcriptions."""
    result = {}
    for line_number, line in enumerate(split_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(";")]
        if len(parts) != 3 or not all(parts):
            raise ValueError(
                f"Invalid UFPR split record at {split_file}:{line_number}; "
                "expected non-empty path;TEXT;split"
            )
        key = Path(parts[0].lstrip("./")).as_posix()
        if key in result:
            raise ValueError(f"Duplicate UFPR split path at {split_file}:{line_number}: {key}")
        label = parts[1].upper()
        try:
            split = _normalize_ufpr_split(parts[2])
        except ValueError as exc:
            raise ValueError(f"{exc} at {split_file}:{line_number}") from exc
        result[key] = (label, split)
    if label_manifest is not None:
        pending = {rel.replace("/", "_"): rel for rel in result}
        with label_manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name = row["entry_name"]
                rel = pending.pop(name, None)
                if rel is None:
                    raise ValueError(f"Duplicate or unknown UFPR scene {name} in {label_manifest}")
                original, split = result[rel]
                resolved = row["resolved_label"].strip().upper()
                if not resolved or row["label"].strip().upper() != original:
                    raise ValueError(f"Invalid UFPR label record for {rel} in {label_manifest}")
                result[rel] = (resolved, split)
        if pending:
            raise ValueError(f"Missing UFPR labels for {len(pending)} scenes in {label_manifest}")
    return result


class UFPRBurstDataset(Dataset):
    """Official UFPR split adapter using center HR and the fixed five-to-nine repeat."""

    def __init__(
        self,
        root: str,
        split_file: str,
        split: str,
        *,
        resolutions: Sequence[str] = ("1920_1080", "1280_0960"),
        layouts: Sequence[str] = ("brazilian", "mercosur"),
        lr_size: Sequence[int] = (32, 72),
        hr_scale: int = 2,
        hr_policy: str = "center_hr_003_baseline",
        reference_first: bool = False,
        label_manifest: str | Path | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if hr_policy != "center_hr_003_baseline":
            raise ValueError("The public recipe supports only center_hr_003_baseline")
        self.root = Path(root).expanduser()
        self.split_file = Path(split_file).expanduser()
        self.lr_size = tuple(map(int, lr_size))
        self.hr_size = tuple(value * int(hr_scale) for value in self.lr_size)
        self.reference_first = bool(reference_first)
        if not self.root.is_dir():
            raise FileNotFoundError(f"UFPR root does not exist: {self.root}")
        if not self.split_file.is_file():
            raise FileNotFoundError(f"UFPR split file does not exist: {self.split_file}")
        selected = {_normalize_ufpr_split(split)}
        records = read_ufpr_split(self.split_file, Path(label_manifest).expanduser() if label_manifest else None)
        self.samples: list[tuple[Path, str, str]] = []
        for resolution in resolutions:
            resolution_root = self.root / str(resolution)
            if not resolution_root.is_dir():
                raise FileNotFoundError(f"UFPR resolution directory does not exist: {resolution_root}")
            for layout in layouts:
                for scene in sorted((resolution_root / str(layout)).glob("plate-*")):
                    if not scene.is_dir() or not self._complete(scene):
                        continue
                    relpath = scene.relative_to(self.root).as_posix()
                    record = self._match_record(records, relpath, scene.name)
                    if record is not None and record[1] in selected:
                        self.samples.append((scene, relpath, record[0]))
        if not self.samples:
            raise ValueError(f"No complete UFPR samples for split={split!r}")

    @staticmethod
    def _match_record(records, relpath: str, name: str):
        candidates = (relpath, "/".join(Path(relpath).parts[1:]), name)
        return next((records[key] for key in candidates if key in records), None)

    @staticmethod
    def _complete(scene: Path) -> bool:
        return all((scene / f"lr-{frame_id:03d}.png").is_file() for frame_id in range(1, 6)) and (
            scene / "hr-003.png"
        ).is_file()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Entry:
        scene, relpath, label = self.samples[index]
        frame_ids = list(UFPR_REPEAT9)
        lrs = torch.stack([
            _image_tensor(_read_rgb(scene / f"lr-{frame_id:03d}.png"), self.lr_size)
            for frame_id in frame_ids
        ])
        ref_index = 4
        if self.reference_first:
            order = canonical_ref_first_indices(len(frame_ids), ref_index)
            lrs = lrs[order]
            frame_ids = [frame_ids[item] for item in order]
            ref_index = 0
        hr_raw = _read_rgb(scene / "hr-003.png")
        return Entry(
            name="_".join(Path(relpath).parts),
            scene_relpath=relpath,
            label=label,
            lrs=lrs,
            lr_ref=lrs[ref_index],
            lr_ref_index=ref_index,
            frame_ids=torch.tensor(frame_ids),
            hr=_image_tensor(hr_raw, self.hr_size),
            hr_valid_mask=_valid_mask(hr_raw.shape[:2], self.hr_size),
        )


__all__ = [
    "RLPRBurstDataset", "UFPRBurstDataset", "UFPR_REPEAT9", "canonical_ref_first_indices",
]
