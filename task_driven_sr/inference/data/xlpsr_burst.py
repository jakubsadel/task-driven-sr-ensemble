from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RamsBurst:
    lrs: torch.Tensor
    frame_paths: list[Path]
    lr_ref_index: int
    selected_window_start: int


class BurstAligner(Protocol):
    def warp_burst(self, lrs: torch.Tensor, *, ref_index: int) -> torch.Tensor:
        ...


def load_rgb_array(path: Path | str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def fit_array_to_xlpsr_canvas(
    image: np.ndarray,
    *,
    target_hw: tuple[int, int] = (32, 72),
) -> np.ndarray:
    target_h, target_w = target_hw
    src_h, src_w = image.shape[:2]
    if src_h < 1 or src_w < 1:
        raise ValueError(f"Invalid image shape: {tuple(image.shape)}")

    scale = min(target_h / src_h, target_w / src_w)
    resized_h = max(1, min(target_h, int(round(src_h * scale))))
    resized_w = max(1, min(target_w, int(round(src_w * scale))))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)

    pad_h = target_h - resized_h
    pad_w = target_w - resized_w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if pad_h == 0 and pad_w == 0:
        return resized.copy()
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REPLICATE)


def select_contiguous_burst_paths(
    frame_paths: list[Path],
    *,
    num_frames: int = 9,
    start_index: int | None = None,
) -> tuple[list[Path], int, int]:
    if not frame_paths:
        raise ValueError("Cannot select burst frames from an empty frame list.")
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    selected_start = 1 if start_index is None and len(frame_paths) >= num_frames + 1 else int(start_index or 0)
    selected = list(frame_paths[selected_start : selected_start + num_frames])
    if not selected:
        selected = [frame_paths[-1]]
        selected_start = max(0, len(frame_paths) - 1)
    while len(selected) < num_frames:
        selected.append(selected[-1])
    lr_ref_index = min(num_frames // 2, num_frames - 1)
    return selected, lr_ref_index, selected_start


def canonical_ref_first_indices(*, length: int, ref_index: int) -> list[int]:
    if length < 1:
        raise ValueError(f"length must be positive, got {length}")
    if not 0 <= ref_index < length:
        raise ValueError(f"ref_index={ref_index} is out of range for length={length}")

    indices = [ref_index]
    for offset in range(1, length):
        left = ref_index - offset
        right = ref_index + offset
        if left >= 0:
            indices.append(left)
        if right < length:
            indices.append(right)
    return indices


def build_rams_burst(
    frame_paths: list[Path],
    *,
    start_index: int | None = None,
    num_frames: int = 9,
    target_hw: tuple[int, int] = (32, 72),
    aligner: BurstAligner | None = None,
) -> RamsBurst:
    selected, lr_ref_index, selected_start = select_contiguous_burst_paths(
        frame_paths,
        num_frames=num_frames,
        start_index=start_index,
    )
    tensors = []
    for path in selected:
        image = fit_array_to_xlpsr_canvas(load_rgb_array(path), target_hw=target_hw)
        tensors.append(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0)
    lrs = torch.stack(tensors, dim=0).clamp(0.0, 1.0)
    if aligner is not None:
        lrs = aligner.warp_burst(lrs, ref_index=lr_ref_index).clamp(0.0, 1.0)
    return RamsBurst(
        lrs=lrs,
        frame_paths=selected,
        lr_ref_index=lr_ref_index,
        selected_window_start=selected_start,
    )


def build_sampling_grid(
    flow: torch.Tensor,
    *,
    align_corners: bool,
) -> torch.Tensor:
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"Expected flow [N,2,H,W], got {tuple(flow.shape)}")

    n, _, h, w = flow.shape
    device = flow.device
    dtype = flow.dtype

    if align_corners:
        xs = torch.linspace(0, w - 1, w, device=device, dtype=dtype)
        ys = torch.linspace(0, h - 1, h, device=device, dtype=dtype)
    else:
        xs = torch.linspace(0.5, w - 0.5, w, device=device, dtype=dtype)
        ys = torch.linspace(0.5, h - 0.5, h, device=device, dtype=dtype)

    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).expand(n, -1, -1, -1)
    sample_grid = base_grid + flow

    if align_corners:
        x_norm = 2.0 * sample_grid[:, 0] / max(w - 1, 1) - 1.0
        y_norm = 2.0 * sample_grid[:, 1] / max(h - 1, 1) - 1.0
    else:
        x_norm = 2.0 * sample_grid[:, 0] / w - 1.0
        y_norm = 2.0 * sample_grid[:, 1] / h - 1.0

    return torch.stack((x_norm, y_norm), dim=-1)


def warp_sequence(
    lrs: torch.Tensor,
    flow: torch.Tensor,
    *,
    mode: str = "bilinear",
    padding_mode: str = "border",
    align_corners: bool = False,
) -> torch.Tensor:
    if lrs.ndim != 4:
        raise ValueError(f"Expected lrs [N,C,H,W], got {tuple(lrs.shape)}")
    if flow.ndim != 4:
        raise ValueError(f"Expected flow [N,2,H,W], got {tuple(flow.shape)}")
    if lrs.shape[0] != flow.shape[0]:
        raise ValueError(f"Sequence length mismatch between lrs {tuple(lrs.shape)} and flow {tuple(flow.shape)}")
    if lrs.shape[-2:] != flow.shape[-2:]:
        raise ValueError(f"Spatial shape mismatch between lrs {tuple(lrs.shape)} and flow {tuple(flow.shape)}")

    grid = build_sampling_grid(flow.to(dtype=lrs.dtype, device=lrs.device), align_corners=align_corners)
    return F.grid_sample(
        lrs.float(),
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
