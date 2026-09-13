from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SBFBurstModelSpec:
    name: str
    weights_name: str
    num_frames: int = 9
