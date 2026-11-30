"""Camera-like low-resolution bursts generated from one high-resolution plate image.

Every frame follows the same chain: warp (shift and scale about the centre), loss of
resolution below the native LR grid (area downsampling, bicubic upsampling), unsharp
masking, gain and contrast, JPEG on the LR grid with a random block offset and an
optional final JPEG re-save. Scene parameters are drawn once per burst. Frames other
than the middle reference get a random shift and scale and a small relative jitter of
the remaining parameters.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class BurstProfile:
    shift_lr: tuple[float, float]
    scale_jitter: tuple[float, float]
    effective_resolution: tuple[float, float]
    sharpen: tuple[float, float]
    sharpen_sigma: float
    gain: tuple[float, float]
    contrast: tuple[float, float]
    jpeg_quality: tuple[float, float]
    resave_quality: int | None = None
    frame_jitter: float = 0.05

    def __post_init__(self):
        for name in ("shift_lr", "scale_jitter", "effective_resolution", "sharpen", "gain", "contrast", "jpeg_quality"):
            low, high = getattr(self, name)
            if not (isfinite(low) and isfinite(high) and 0 <= low <= high):
                raise ValueError(f"{name} must be a finite, ordered non-negative range, got {(low, high)}")
        if self.scale_jitter[1] >= 1:
            raise ValueError("scale_jitter must lie in [0, 1) to keep every warp scale positive")
        if not (0 < self.effective_resolution[0] and self.effective_resolution[1] <= 1):
            raise ValueError("effective_resolution must lie in (0, 1]")
        if not (1 <= self.jpeg_quality[0] and self.jpeg_quality[1] <= 100):
            raise ValueError("jpeg_quality must lie in [1, 100]")
        if self.resave_quality is not None:
            if (isinstance(self.resave_quality, bool) or not isinstance(self.resave_quality, Integral)
                    or not 1 <= self.resave_quality <= 100):
                raise ValueError("resave_quality must be an integer in [1, 100]")
        if not isfinite(self.sharpen_sigma) or self.sharpen_sigma <= 0:
            raise ValueError("sharpen_sigma must be finite and positive")
        if not 0 <= self.frame_jitter < 1:
            raise ValueError("frame_jitter must lie in [0, 1)")


def load_profiles(path: Path | str) -> dict[str, BurstProfile]:
    raw = yaml.safe_load(Path(path).read_text())
    return {name: BurstProfile(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})
            for name, values in raw.items()}


def _jpeg(image: np.ndarray, quality: int, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    top, left = offset
    padded = cv2.copyMakeBorder(image, top, 0, left, 0, cv2.BORDER_REPLICATE)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(padded, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)[top:, left:]


def synthesize_burst(hr: np.ndarray, lr_size: tuple[int, int], profile: BurstProfile, seed: int,
                     length: int = 9) -> list[np.ndarray]:
    """Return ``length`` uint8 RGB frames of size ``lr_size`` (width, height); the middle one is the reference."""
    if hr.dtype != np.uint8 or hr.ndim != 3 or hr.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB HR image")
    width, height = map(int, lr_size)
    if width < 4 or height < 3 or length < 1:
        raise ValueError(f"Invalid LR size {lr_size} or burst length {length}")
    rng = np.random.default_rng(seed)
    draw = lambda r: float(rng.uniform(*r))
    shift, scale_jitter = draw(profile.shift_lr), draw(profile.scale_jitter)
    scene = dict(resolution=draw(profile.effective_resolution), sharpen=draw(profile.sharpen),
                 gain=draw(profile.gain), contrast=draw(profile.contrast), quality=draw(profile.jpeg_quality))
    source = hr.astype(np.float32)
    h, w = hr.shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    reference = length // 2
    frames = []
    for index in range(length):
        if index == reference:
            dx = dy = 0.0
            scale = 1.0
            value = dict(scene)
        else:
            dx, dy = rng.uniform(-shift, shift, 2) * (w / width, h / height)
            scale = 1 + rng.uniform(-scale_jitter, scale_jitter)
            value = {k: v * (1 + rng.uniform(-profile.frame_jitter, profile.frame_jitter)) for k, v in scene.items()}
        warp = np.float32([[scale, 0, (1 - scale) * cx + dx], [0, scale, (1 - scale) * cy + dy]])
        image = cv2.warpAffine(source, warp, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        resolution = min(1.0, value["resolution"])
        small = (max(4, round(width * resolution)), max(3, round(height * resolution)))
        image = cv2.resize(cv2.resize(image, small, interpolation=cv2.INTER_AREA), (width, height),
                           interpolation=cv2.INTER_CUBIC)
        blurred = cv2.GaussianBlur(image, (0, 0), profile.sharpen_sigma, borderType=cv2.BORDER_REPLICATE)
        image = image + value["sharpen"] * (image - blurred)
        image = np.clip(image / 255.0, 0, 1)
        image = np.clip((image * value["gain"] - 0.5) * value["contrast"] + 0.5, 0, 1)
        frame = np.rint(image * 255).astype(np.uint8)
        offset = (int(rng.integers(0, 8)), int(rng.integers(0, 8)))
        frame = _jpeg(frame, int(np.clip(round(value["quality"]), 1, 100)), offset)
        if profile.resave_quality is not None:
            frame = _jpeg(frame, profile.resave_quality)
        frames.append(frame)
    return frames
