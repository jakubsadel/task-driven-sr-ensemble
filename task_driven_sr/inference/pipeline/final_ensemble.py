from __future__ import annotations

from dataclasses import replace

from PIL import Image

from task_driven_sr.inference.runtime_config import (
    FINAL_FRAME_SOURCE_IDS,
    FINAL_FRAME_TOP_K,
    FINAL_METHOD_NAME,
    FINAL_OCR_SET_NAME,
    FINAL_SOURCE_SET_NAME,
    FINAL_SOURCE_WEIGHTS,
    FINAL_SR_SOURCE_IDS,
)
from task_driven_sr.inference.utils.french_lp_format import normalize_lp_text
from task_driven_sr.inference.utils.xlpsr_fusion import row_from_slot_sources


def _final_source_ids(sr_sources: dict[str, Image.Image]) -> list[str]:
    return [source_id for source_id in FINAL_SR_SOURCE_IDS if source_id in sr_sources]


def _final_ocr_items(source_predictions, sr_sources: dict[str, Image.Image]):
    final_source_ids = set(_final_source_ids(sr_sources))
    return [item for item in source_predictions if str(item.source_id) in final_source_ids]


def _ocr_items_for_source(source_predictions, source_id: str):
    return [item for item in source_predictions if str(item.source_id) == source_id]


def _ocr_source_row(sequence_id: str, source_predictions, source_id: str) -> dict[str, object] | None:
    items = _ocr_items_for_source(source_predictions, source_id)
    if not items:
        return None
    return row_from_slot_sources(
        scene=sequence_id,
        source_id=f"{source_id}__{FINAL_OCR_SET_NAME}__{FINAL_METHOD_NAME}",
        items=items,
    )


def _runtime_frame_source_rows(sequence_id: str, source_predictions) -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    for source_id in FINAL_FRAME_SOURCE_IDS:
        row = _ocr_source_row(sequence_id, source_predictions, source_id)
        if row is not None:
            rows[source_id] = row
    return rows


def _float_row(row: dict[str, object], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _nonblank_count(text: object) -> int:
    return sum(1 for char in normalize_lp_text(str(text), allow_underscore=True) if char != "_")


def _select_runtime_frame_sources(frame_rows: dict[str, dict[str, object]], *, k: int = FINAL_FRAME_TOP_K) -> tuple[str, ...]:
    ranked = sorted(
        ((source_id, row) for source_id, row in frame_rows.items() if source_id in FINAL_FRAME_SOURCE_IDS),
        key=lambda item: (
            _float_row(item[1], "format_valid"),
            _float_row(item[1], "confidence"),
            _float_row(item[1], "template_min_char_confidence"),
            _float_row(item[1], "template_mean_margin"),
            _nonblank_count(item[1].get("challenge_prediction", "")),
            -FINAL_FRAME_SOURCE_IDS.index(item[0]),
        ),
        reverse=True,
    )
    return tuple(source_id for source_id, _row in ranked[: max(0, int(k))])


def _weighted_final_ocr_items(
    source_predictions,
    sr_sources: dict[str, Image.Image],
    *,
    selected_frame_source_ids: tuple[str, ...],
):
    selected_sources = {
        source_id
        for source_id in _final_source_ids(sr_sources)
        if not source_id.startswith("frame_")
    }
    selected_sources.update(source_id for source_id in selected_frame_source_ids if source_id in sr_sources)
    output = []
    for item in _final_ocr_items(source_predictions, sr_sources):
        source_id = str(item.source_id)
        if source_id not in selected_sources:
            continue
        weight = float(FINAL_SOURCE_WEIGHTS.get(source_id, 0.0))
        if weight <= 0.0:
            continue
        output.append(replace(item, weight=float(item.weight) * weight))
    return output


def _predict_final_row(sequence_id: str, source_predictions, sr_sources: dict[str, Image.Image]) -> dict[str, object] | None:
    frame_rows = _runtime_frame_source_rows(sequence_id, source_predictions)
    selected_frames = _select_runtime_frame_sources(frame_rows, k=FINAL_FRAME_TOP_K)
    final_items = _weighted_final_ocr_items(
        source_predictions,
        sr_sources,
        selected_frame_source_ids=selected_frames,
    )
    if not final_items:
        return None
    return row_from_slot_sources(
        scene=sequence_id,
        source_id=f"{FINAL_SOURCE_SET_NAME}__{FINAL_OCR_SET_NAME}__{FINAL_METHOD_NAME}",
        items=final_items,
    )


def _predict_final_text(sequence_id: str, source_predictions, sr_sources: dict[str, Image.Image]) -> str:
    row = _predict_final_row(sequence_id, source_predictions, sr_sources)
    if row is None:
        return "_______"
    return str(row.get("challenge_prediction", "_______"))
