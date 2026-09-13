from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from task_driven_sr.inference.data.xlpsr_io import ensure_sequence_output
from task_driven_sr.inference.pipeline.final_ensemble import (
    _select_runtime_frame_sources,
    _weighted_final_ocr_items,
)
from task_driven_sr.inference.pipeline.sources import _build_sr_sources
from task_driven_sr.inference.pipeline.sr_selection import _select_sr_image_source_from_rows
from task_driven_sr.inference.run_inference import _build_parser, main
from task_driven_sr.inference.runtime_config import FINAL_SOURCE_WEIGHTS
from task_driven_sr.inference.utils.xlpsr_fusion import SourceSlotProbs, row_from_slot_sources


def _slot_probabilities(text: str, confidence: float = 0.9) -> tuple[np.ndarray, str]:
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
    probabilities = np.full((8, len(alphabet)), 0.001, dtype=np.float32)
    for slot, character in enumerate(text):
        probabilities[slot, alphabet.index(character)] = confidence
    return probabilities, alphabet


def test_sequence_output_rejects_current_and_parent_directory_ids(tmp_path: Path) -> None:
    for sequence_id in (".", ".."):
        with pytest.raises(ValueError, match="Invalid sequence_id"):
            ensure_sequence_output(tmp_path, sequence_id)


def test_cli_requires_gpu_selection_through_cuda_visible_devices() -> None:
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["--device", "cuda:1"])


def test_runtime_selects_seven_best_frames_and_weights_only_them() -> None:
    image = Image.new("RGB", (8, 4))
    frame_rows = {
        f"frame_{index:02d}": {
            "format_valid": "1",
            "confidence": "0.8",
            "template_min_char_confidence": "0.7",
            "template_mean_margin": "0.1",
            "challenge_prediction": "AB123AA",
        }
        for index in range(10)
    }
    selected = _select_runtime_frame_sources(frame_rows)

    assert selected == tuple(f"frame_{index:02d}" for index in range(7))

    sr_sources = {
        **{f"frame_{index:02d}": image for index in range(10)},
        **{source_id: image for source_id in ("rams_s0", "rams_s1", "magnat", "sbf_s0", "sbf_s1")},
    }
    probabilities, alphabet = _slot_probabilities("AB123AA")
    predictions = [
        SourceSlotProbs(source_id, "fastplate", probabilities, alphabet)
        for source_id in sr_sources
    ]

    weighted = _weighted_final_ocr_items(
        predictions,
        sr_sources,
        selected_frame_source_ids=selected,
    )

    by_source = {item.source_id: item.weight for item in weighted}
    assert set(by_source) == {*selected, "rams_s0", "rams_s1", "magnat", "sbf_s0", "sbf_s1"}
    assert by_source == {source_id: FINAL_SOURCE_WEIGHTS[source_id] for source_id in by_source}


def test_sr_sources_preserve_two_rams_two_sbf_and_fixed_canvas_magnat(tmp_path: Path) -> None:
    frames = []
    for index in range(10):
        path = tmp_path / f"img_{index:02d}.png"
        Image.new("RGB", (8, 4), (index, index, index)).save(path)
        frames.append(path)

    class RAMS:
        available = True

        def __init__(self) -> None:
            self.starts: list[int | None] = []

        def run(self, _frames: list[Path], *, start_index: int | None = None) -> Image.Image:
            self.starts.append(start_index)
            return Image.new("RGB", (16, 8))

    class SBF(RAMS):
        def has_model(self, name: str) -> bool:
            return name == "sbf9_mix_best"

        def run(self, name: str, _frames: list[Path], *, start_index: int | None = None) -> Image.Image:
            assert name == "sbf9_mix_best"
            self.starts.append(start_index)
            return Image.new("RGB", (16, 8))

    class MagNAt:
        available = True

        def __init__(self) -> None:
            self.modes: list[str] = []

        def run(self, _frames: list[Path], *, input_mode: str) -> Image.Image:
            self.modes.append(input_mode)
            return Image.new("RGB", (16, 8))

    rams, sbf, magnat = RAMS(), SBF(), MagNAt()
    sources = _build_sr_sources(frames, rams, sbf, magnat, scale=2)

    assert set(sources) == {
        *(f"frame_{index:02d}" for index in range(10)),
        "rams_s0",
        "rams_s1",
        "magnat",
        "sbf_s0",
        "sbf_s1",
    }
    assert rams.starts == [1, 0]
    assert sbf.starts == [0, 1]
    assert magnat.modes == ["fixed_canvas"]


def test_french_template_fusion_abstains_and_sr_ties_are_stable() -> None:
    probabilities, alphabet = _slot_probabilities("AB123A_", confidence=0.9)
    row = row_from_slot_sources(
        scene="seq_000",
        source_id="unit",
        items=[SourceSlotProbs("rams_s1", "fastplate", probabilities, alphabet)],
    )

    assert row["selected_template_decoder"] == "LLDDDLL"
    assert row["challenge_prediction"] == "AB123A_"

    tied_rows = {
        source_id: {
            "challenge_prediction": "AB123A_",
            "format_valid": "1",
            "confidence": "0.8",
            "template_min_char_confidence": "0.7",
            "template_mean_margin": "0.1",
        }
        for source_id in ("rams_s0", "rams_s1", "sbf_s1")
    }
    assert _select_sr_image_source_from_rows(tied_rows, "AB123AA") == "rams_s1"


def test_main_rejects_an_incomplete_model_ensemble_before_reading_input(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError) as error:
        main(
            [
                "--input-dir",
                str(tmp_path / "missing-input"),
                "--output-dir",
                str(tmp_path / "output"),
                "--models-dir",
                str(tmp_path / "models"),
                "--device",
                "cpu",
                "--ocr-provider-mode",
                "cpu",
            ]
        )

    message = str(error.value)
    assert "PWC" in message
    assert "RAMS" in message
    assert "SBFBurst" in message
    assert "MagNAt" in message
    assert "FastPlate" in message
    assert "4" in message
