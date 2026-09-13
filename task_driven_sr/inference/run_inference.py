from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from task_driven_sr.inference.data.xlpsr_io import ensure_sequence_output, list_sequence_frames, load_sequence_ids, write_text
from task_driven_sr.inference.pipeline.backend_factory import (
    _build_magnat_backend,
    _build_ocr_backend,
    _build_pwc_aligner,
    _build_rams_backend,
    _build_sbfburst_backend,
)
from task_driven_sr.inference.pipeline.final_ensemble import _predict_final_text
from task_driven_sr.inference.pipeline.sources import _build_sr_sources, _default_sr_image_source
from task_driven_sr.inference.pipeline.sr_selection import _select_sr_image_source
from task_driven_sr.inference.runtime_config import (
    FINAL_METHOD_NAME,
    FINAL_OCR_PROVIDER_MODE,
    FINAL_OCR_SET_NAME,
    FINAL_SOURCE_SET_NAME,
)

if TYPE_CHECKING:
    from task_driven_sr.inference.models.backends.magnat_sr import MagNAtSRBackend
    from task_driven_sr.inference.models.backends.rams_sr import RAMSSRBackend
    from task_driven_sr.inference.models.backends.sbfburst_sr import SBFBurstSRBackend
    from task_driven_sr.inference.ocr.fastplate_onnx import FastPlateEnsemble


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run task-driven license-plate super-resolution inference.")
    parser.add_argument("--input-dir", type=Path, default=Path("/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--models-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cuda:0", "cpu"), default="auto",
        help="Use logical GPU 0; select the physical GPU with CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument("--ocr-provider-mode", choices=("cpu", "cuda", "auto"), default=FINAL_OCR_PROVIDER_MODE)
    return parser


def _require_complete_runtime(pwc_aligner, sr_backend, sbf_backend, magnat_backend, ocr_backend) -> None:
    errors: list[str] = []
    if not pwc_aligner.available:
        errors.append(f"PWC: {pwc_aligner.error or 'backend unavailable'}")
    if not sr_backend.available:
        errors.append(f"RAMS: weights were not loaded from {sr_backend.model_path}")
    if not sbf_backend.available or not sbf_backend.has_model("sbf9_mix_best"):
        errors.append(f"SBFBurst: {sbf_backend.error or 'sbf9_mix_best unavailable'}")
    if not magnat_backend.available:
        errors.append(f"MagNAt: {magnat_backend.error or 'backend unavailable'}")
    if not ocr_backend.available:
        missing = ", ".join(ocr_backend.missing_model_ids) or "unknown"
        errors.append(
            f"FastPlate: expected 4 OCR models, loaded {len(ocr_backend.predictors)}; missing: {missing}"
        )
    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise RuntimeError(f"Inference requires the complete pretrained ensemble:\n{details}")


def process_sequence(
    input_dir: Path,
    output_dir: Path,
    sequence_id: str,
    *,
    sr_backend: RAMSSRBackend,
    sbf_backend: SBFBurstSRBackend,
    magnat_backend: MagNAtSRBackend,
    ocr_backend: FastPlateEnsemble,
) -> None:
    frames = list_sequence_frames(input_dir, sequence_id)
    sequence_output = ensure_sequence_output(output_dir, sequence_id)
    sr_sources = _build_sr_sources(
        frames,
        sr_backend=sr_backend,
        sbf_backend=sbf_backend,
        magnat_backend=magnat_backend,
        scale=2,
    )
    selected_sr_source = _default_sr_image_source(sr_sources)
    source_predictions = ocr_backend.predict_source_slot_probs(sr_sources)
    if not source_predictions:
        raise RuntimeError(f"FastPlate produced no OCR predictions for sequence {sequence_id!r}.")
    text = _predict_final_text(sequence_id, source_predictions, sr_sources)
    selected_sr_source = _select_sr_image_source(
        sequence_id,
        source_predictions,
        sr_sources,
        final_text=text,
    )
    sr_sources[selected_sr_source].save(sequence_output / "sr.png")
    write_text(output_dir, sequence_id, text)
    print(f"[OK] {sequence_id}: {frames[0].name} -> sr.png ({selected_sr_source}), text.txt", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    pwc_aligner = _build_pwc_aligner(args.models_dir, device=str(args.device))
    sr_backend = _build_rams_backend(args.models_dir, device=str(args.device), aligner=pwc_aligner)
    sbf_backend = _build_sbfburst_backend(args.models_dir, device=str(args.device))
    magnat_backend = _build_magnat_backend(args.models_dir, device=str(args.device))
    ocr_backend = _build_ocr_backend(
        args.models_dir,
        min_confidence=0.25,
        provider_mode=str(args.ocr_provider_mode),
    )
    _require_complete_runtime(pwc_aligner, sr_backend, sbf_backend, magnat_backend, ocr_backend)

    print("Loaded PWC burst alignment, RAMS, SBFBurst, and MagNAt SR backends.", flush=True)
    providers = sorted({tuple(predictor.session.get_providers()) for predictor in ocr_backend.predictors})
    print(
        f"Loaded {len(ocr_backend.predictors)} FastPlate OCR models "
        f"(provider_mode={args.ocr_provider_mode}, sessions={providers}).",
        flush=True,
    )
    print(
        f"Final decoder: {FINAL_SOURCE_SET_NAME} + {FINAL_OCR_SET_NAME} + {FINAL_METHOD_NAME}.",
        flush=True,
    )
    sequence_ids = load_sequence_ids(args.input_dir)
    for sequence_id in sequence_ids:
        process_sequence(
            args.input_dir,
            args.output_dir,
            sequence_id,
            sr_backend=sr_backend,
            sbf_backend=sbf_backend,
            magnat_backend=magnat_backend,
            ocr_backend=ocr_backend,
        )
    print(f"Processed {len(sequence_ids)} sequences.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
