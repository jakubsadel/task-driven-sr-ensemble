from __future__ import annotations

from itertools import zip_longest

from PIL import Image

from task_driven_sr.inference.pipeline.final_ensemble import _float_row, _nonblank_count, _ocr_items_for_source
from task_driven_sr.inference.pipeline.sources import _default_sr_image_source
from task_driven_sr.inference.runtime_config import FINAL_METHOD_NAME, FINAL_OCR_SET_NAME, FINAL_SR_IMAGE_SOURCE_IDS
from task_driven_sr.inference.utils.french_lp_format import normalize_lp_text
from task_driven_sr.inference.utils.xlpsr_fusion import row_from_slot_sources


def _sr_image_source_rows(
    sequence_id: str,
    source_predictions,
    sr_sources: dict[str, Image.Image],
    *,
    source_ids: tuple[str, ...] = FINAL_SR_IMAGE_SOURCE_IDS,
) -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    for source_id in source_ids:
        if source_id not in sr_sources:
            continue
        items = _ocr_items_for_source(source_predictions, source_id)
        if not items:
            continue
        rows[source_id] = row_from_slot_sources(
            scene=sequence_id,
            source_id=f"{source_id}__{FINAL_OCR_SET_NAME}__{FINAL_METHOD_NAME}",
            items=items,
        )
    return rows


def _prediction_overlap(reference_text: object, candidate_text: object) -> int:
    reference = normalize_lp_text(str(reference_text), allow_underscore=True)
    candidate = normalize_lp_text(str(candidate_text), allow_underscore=True)
    return sum(
        1
        for reference_char, candidate_char in zip_longest(reference, candidate, fillvalue="")
        if reference_char and reference_char != "_" and reference_char == candidate_char
    )


def _select_sr_image_source_from_rows(
    source_rows: dict[str, dict[str, object]],
    final_text: str,
    *,
    source_ids: tuple[str, ...] = FINAL_SR_IMAGE_SOURCE_IDS,
) -> str | None:
    available = [source_id for source_id in source_ids if source_id in source_rows]
    if not available:
        return None
    return max(
        available,
        key=lambda source_id: (
            _prediction_overlap(final_text, source_rows[source_id].get("challenge_prediction", "")),
            _float_row(source_rows[source_id], "format_valid"),
            _float_row(source_rows[source_id], "confidence"),
            _float_row(source_rows[source_id], "template_min_char_confidence"),
            _float_row(source_rows[source_id], "template_mean_margin"),
            _nonblank_count(source_rows[source_id].get("challenge_prediction", "")),
            -source_ids.index(source_id),
        ),
    )


def _select_sr_image_source(
    sequence_id: str,
    source_predictions,
    sr_sources: dict[str, Image.Image],
    *,
    final_text: str,
) -> str:
    source_rows = _sr_image_source_rows(sequence_id, source_predictions, sr_sources)
    selected = _select_sr_image_source_from_rows(source_rows, final_text)
    return selected or _default_sr_image_source(sr_sources)
