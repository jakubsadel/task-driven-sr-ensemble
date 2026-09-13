from __future__ import annotations

from pathlib import Path

from PIL import Image

from task_driven_sr.inference.data.image_utils import load_rgb
from task_driven_sr.inference.models.backends.magnat_sr import MagNAtSRBackend
from task_driven_sr.inference.models.backends.rams_sr import RAMSSRBackend
from task_driven_sr.inference.models.backends.sbfburst_sr import SBFBurstSRBackend
from task_driven_sr.inference.runtime_config import (
    FINAL_MAGNAT_SOURCE_MODES,
    FINAL_SR_IMAGE_SOURCE_IDS,
    MAGNAT_SOURCE_IDS_BY_INPUT_MODE,
)


def _build_sr_sources(
    frames: list[Path],
    sr_backend: RAMSSRBackend,
    sbf_backend: SBFBurstSRBackend,
    magnat_backend: MagNAtSRBackend,
    scale: int,
    magnat_source_modes: tuple[str, ...] = FINAL_MAGNAT_SOURCE_MODES,
) -> dict[str, Image.Image]:
    unavailable = [
        name
        for name, backend in (("RAMS", sr_backend), ("SBFBurst", sbf_backend), ("MagNAt", magnat_backend))
        if not backend.available
    ]
    if unavailable:
        raise RuntimeError(f"Required SR backends are unavailable: {', '.join(unavailable)}")
    if not sbf_backend.has_model("sbf9_mix_best"):
        raise RuntimeError("Required SBFBurst model 'sbf9_mix_best' is unavailable.")

    sources = {f"frame_{index:02d}": load_rgb(path) for index, path in enumerate(frames[:10])}
    sources["rams_s1"] = sr_backend.run(frames, start_index=1)
    sources["rams_s0"] = sr_backend.run(frames, start_index=0)
    for input_mode in magnat_source_modes:
        source_id = MAGNAT_SOURCE_IDS_BY_INPUT_MODE.get(input_mode)
        if source_id is None:
            raise ValueError(f"Unsupported MagNAt source mode {input_mode!r}")
        sources[source_id] = magnat_backend.run(frames[:10], input_mode=input_mode)
    sources["sbf_s0"] = sbf_backend.run("sbf9_mix_best", frames, start_index=0)
    sources["sbf_s1"] = sbf_backend.run("sbf9_mix_best", frames, start_index=1)
    return sources


def _default_sr_image_source(sr_sources: dict[str, Image.Image]) -> str:
    for source_id in FINAL_SR_IMAGE_SOURCE_IDS:
        if source_id in sr_sources:
            return source_id
    raise RuntimeError("No required SR image source is available.")
