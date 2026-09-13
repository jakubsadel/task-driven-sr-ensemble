from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: Path | str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def fit_image_to_canvas(
    image: Image.Image,
    *,
    target_size: tuple[int, int],
    keep_aspect_ratio: bool = True,
) -> Image.Image:
    target_width, target_height = target_size
    rgb = image.convert("RGB")
    if not keep_aspect_ratio:
        return rgb.resize((target_width, target_height), Image.Resampling.BICUBIC)

    scale = min(target_width / rgb.width, target_height / rgb.height)
    resized_width = max(1, min(target_width, int(round(rgb.width * scale))))
    resized_height = max(1, min(target_height, int(round(rgb.height * scale))))
    resized = rgb.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    array = np.asarray(resized)

    pad_left = (target_width - resized_width) // 2
    pad_right = target_width - resized_width - pad_left
    pad_top = (target_height - resized_height) // 2
    pad_bottom = target_height - resized_height - pad_top
    padded = np.pad(
        array,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="edge",
    )
    return Image.fromarray(padded.astype(np.uint8), mode="RGB")


def pil_to_chw_float(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return np.transpose(array, (2, 0, 1)).copy()


def tensor_chw_to_pil(array: np.ndarray) -> Image.Image:
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError(f"Expected CHW RGB array, got shape {array.shape}")
    hwc = np.transpose(np.clip(array, 0.0, 1.0), (1, 2, 0))
    return Image.fromarray((hwc * 255.0).round().astype(np.uint8), mode="RGB")


def select_burst_frames(frames: list[Path], num_frames: int = 9, start_index: int | None = None) -> list[Path]:
    if not frames:
        raise ValueError("Cannot select burst frames from an empty frame list.")
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if start_index is not None:
        selected = frames[int(start_index) : int(start_index) + num_frames]
    elif len(frames) >= num_frames + 1:
        selected = frames[1 : 1 + num_frames]
    else:
        selected = frames[:num_frames]
    if not selected:
        selected = [frames[-1]]
    while len(selected) < num_frames:
        selected.append(selected[-1])
    return selected
