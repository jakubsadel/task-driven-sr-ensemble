from __future__ import annotations

from pathlib import Path

from task_driven_sr.inference.models.backends.magnat_sr import MagNAtSRBackend
from task_driven_sr.inference.models.backends.pwc_alignment import PWCSequenceAligner
from task_driven_sr.inference.models.backends.rams_sr import RAMSSRBackend
from task_driven_sr.inference.models.backends.sbfburst_sr import SBFBurstSRBackend
from task_driven_sr.inference.ocr.fastplate_onnx import FastPlateEnsemble, resolve_onnx_providers
from task_driven_sr.inference.runtime_config import FINAL_SBF_SPECS


def _build_pwc_aligner(models_dir: Path, device: str) -> PWCSequenceAligner:
    return PWCSequenceAligner(
        weights_path=models_dir / "pwc" / "pwcnet-network-default.pth",
        device=device,
    )


def _build_rams_backend(models_dir: Path, device: str, aligner: PWCSequenceAligner) -> RAMSSRBackend:
    return RAMSSRBackend(
        model_path=models_dir / "rams" / "RAMS_MIXED_CHARCONS_best.pth",
        device=device,
        aligner=aligner,
    )


def _build_sbfburst_backend(models_dir: Path, device: str) -> SBFBurstSRBackend:
    return SBFBurstSRBackend(
        models_dir=models_dir,
        device=device,
        specs=FINAL_SBF_SPECS,
    )


def _build_magnat_backend(models_dir: Path, device: str) -> MagNAtSRBackend:
    return MagNAtSRBackend(
        models_dir=models_dir,
        device=device,
    )


def _build_ocr_backend(models_dir: Path, min_confidence: float, provider_mode: str) -> FastPlateEnsemble:
    return FastPlateEnsemble(
        models_dir / "fastplate",
        min_confidence=min_confidence,
        providers=resolve_onnx_providers(provider_mode),
    )
