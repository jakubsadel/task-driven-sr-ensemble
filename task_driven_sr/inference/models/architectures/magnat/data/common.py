from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Sequence, Union

import cv2
import numpy as np
import torch


def frame_sort_key(path: Path) -> tuple[int, str]:
    try:
        return int(path.stem), path.name
    except ValueError:
        return 10**9, path.name


def scene_relpath(scene_dir: Path, root: Path, *, fallback_to_name: bool = False) -> Path:
    try:
        return scene_dir.relative_to(root)
    except ValueError:
        if fallback_to_name:
            return Path(scene_dir.name)
        raise


def iter_clean_lines(path: Path) -> Iterator[str]:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        yield line


def resolve_existing_path(
    value: Optional[Union[str, Path]],
    candidate_roots: Sequence[Path],
    *,
    required: bool = False,
) -> Optional[Path]:
    if value in (None, ""):
        return None

    path = Path(value)
    if path.is_absolute():
        if path.exists():
            return path
        if required:
            raise FileNotFoundError(f"Path does not exist: {path}")
        return None

    for root in candidate_roots:
        candidate = root / path
        if candidate.exists():
            return candidate

    if required:
        searched = ", ".join(str(root / path) for root in candidate_roots)
        raise FileNotFoundError(f"Path does not exist. Searched: {searched}")
    return None


def load_rgb_array(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_tensor_chw(image: np.ndarray) -> torch.Tensor:
    if image.ndim != 3:
        raise ValueError(f"Expected HWC image, got {tuple(image.shape)}")
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
