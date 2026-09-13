from __future__ import annotations

from task_driven_sr.inference.models.backends.magnat_modes import MAGNAT_FIXED_CANVAS_INPUT_MODE, MAGNAT_NATIVE_INPUT_MODE
from task_driven_sr.inference.models.backends.sbfburst_specs import SBFBurstModelSpec


FINAL_FRAME_SOURCE_IDS = tuple(f"frame_{index:02d}" for index in range(10))
FINAL_FRAME_TOP_K = 7
FINAL_SR_SOURCE_IDS = (
    *FINAL_FRAME_SOURCE_IDS,
    "rams_s0",
    "rams_s1",
    "magnat",
    "sbf_s0",
    "sbf_s1",
)
FINAL_SR_IMAGE_SOURCE_IDS = (
    "rams_s1",
    "rams_s0",
    "magnat",
    "sbf_s1",
    "sbf_s0",
)
FINAL_SOURCE_SET_NAME = "top7_frames_plus_weighted_rams_plus_magnat_plus_sbf"
MAGNAT_SOURCE_ID = "magnat"
MAGNAT_NATIVE_SOURCE_ID = "magnat_native"
MAGNAT_SOURCE_IDS_BY_INPUT_MODE = {
    MAGNAT_NATIVE_INPUT_MODE: MAGNAT_NATIVE_SOURCE_ID,
    MAGNAT_FIXED_CANVAS_INPUT_MODE: MAGNAT_SOURCE_ID,
}
FINAL_MAGNAT_SOURCE_MODES = (MAGNAT_FIXED_CANVAS_INPUT_MODE,)
FINAL_SOURCE_WEIGHTS = {
    **{source_id: 1.00 for source_id in FINAL_FRAME_SOURCE_IDS},
    "rams_s0": 1.35,
    "rams_s1": 0.55,
    MAGNAT_SOURCE_ID: 1.30,
    "sbf_s0": 0.55,
    "sbf_s1": 0.30,
}
FASTPLATE_OCR_SET_NAME = "fastplate_all"
FINAL_OCR_SET_NAME = FASTPLATE_OCR_SET_NAME
FINAL_OCR_PROVIDER_MODE = "cuda"
FINAL_METHOD_NAME = "char_fusion"
FINAL_SBF_SPECS = (
    SBFBurstModelSpec(
        name="sbf9_mix_best",
        weights_name="SBFBurstRGBx2_sbf9_mix_best.pth",
        num_frames=9,
    ),
)
