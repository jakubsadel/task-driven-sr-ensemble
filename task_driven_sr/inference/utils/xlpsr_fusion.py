from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from task_driven_sr.inference.utils.french_lp_format import (
    FRENCH_LP_TEMPLATE_BY_NAME,
    FRENCH_LP_TEMPLATE_NAMES,
    XLPSR_CHALLENGE_CHARSET,
    apply_confidence_abstention,
    decode_french_lp_template_probs,
    is_valid_french_lp,
    normalize_lp_text,
)


FREQUENT_TEMPLATE_DECODERS = ("LLDDDLL", "DDDDLLDD", "DDDLLLDD")
RARE_TEMPLATE_DECODERS = ("DDLLLDDD", "DDDLLDDD")
DEFAULT_RARE_TEMPLATE_MIN_CONF_DELTA = 0.08
DEFAULT_DECODER = "template_confidence_best_gated5"


@dataclass(frozen=True)
class SourceSlotProbs:
    source_id: str
    model_id: str
    probabilities: object
    alphabet: str
    weight: float = 1.0


def _float(row: dict[str, object], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values) -> float:
    numeric = [float(value) for value in values]
    return float(sum(numeric) / len(numeric)) if numeric else 0.0


def _greedy_from_token_probs(token_probs: list[list[float]], charset: list[str], *, threshold: float = 0.0) -> tuple[str, list[float]]:
    text: list[str] = []
    confidences: list[float] = []
    for row in token_probs:
        if not row:
            text.append("_")
            confidences.append(0.0)
            continue
        best_index = max(range(len(row)), key=lambda index: row[index])
        best_prob = float(row[best_index])
        text.append(charset[best_index] if best_prob >= threshold and best_prob > 0.0 else "_")
        confidences.append(best_prob)
    return "".join(text), confidences


def _infer_target_length(prediction: str, default_target_length: int) -> int:
    normalized = normalize_lp_text(prediction, allow_underscore=True)
    if len(normalized) >= 9:
        return 9
    if len(normalized) == 8:
        return 8
    return int(default_target_length)


def _challenge_fields(
    *,
    prediction: str,
    confidences: list[float],
    confidence_threshold: float,
    default_target_length: int,
) -> dict[str, object]:
    target_length = _infer_target_length(prediction, default_target_length)
    challenge_prediction = apply_confidence_abstention(
        prediction,
        confidences,
        threshold=confidence_threshold,
        target_length=target_length,
    )
    return {
        "challenge_prediction": challenge_prediction,
        "format_valid": int(is_valid_french_lp(challenge_prediction)),
        "challenge_score_proxy": "",
        "wrong_non_empty_chars": "",
    }


def _challenge_prediction_rows(
    *,
    variant: str,
    scene: str,
    predictor: str,
    raw_prediction: str,
    raw_confidence: float,
    raw_char_confidences: list[float],
    template_predictions: dict[str, object],
    confidence_threshold: float,
    default_target_length: int,
    checkpoint_path: str,
    rare_template_min_conf_delta: float = DEFAULT_RARE_TEMPLATE_MIN_CONF_DELTA,
) -> list[dict[str, object]]:
    def build_row(
        *,
        challenge_decoder: str,
        selected_template_decoder: str,
        prediction: str,
        challenge_prediction: str,
        format_valid: int,
        confidence: float,
        template_min_char_confidence,
        template_mean_margin,
    ) -> dict[str, object]:
        return {
            "variant": variant,
            "scene": scene,
            "predictor": predictor,
            "challenge_decoder": challenge_decoder,
            "selected_template_decoder": selected_template_decoder,
            "gt": "",
            "prediction": prediction,
            "challenge_prediction": challenge_prediction,
            "format_valid": format_valid,
            "challenge_score_proxy": "",
            "wrong_non_empty_chars": "",
            "confidence": confidence,
            "template_min_char_confidence": template_min_char_confidence,
            "template_mean_margin": template_mean_margin,
            "char_correct": "",
            "char_total": "",
            "char_predicted": "",
            "char_accuracy": "",
            "char_accuracy_percent": "",
            "char_precision": "",
            "char_coverage": "",
            "exact_match": "",
            "norm_edit_distance": "",
            "checkpoint_path": checkpoint_path,
        }

    rows: list[dict[str, object]] = []
    greedy_fields = _challenge_fields(
        prediction=raw_prediction,
        confidences=raw_char_confidences,
        confidence_threshold=confidence_threshold,
        default_target_length=default_target_length,
    )
    rows.append(
        build_row(
            challenge_decoder="greedy",
            selected_template_decoder="",
            prediction=raw_prediction,
            challenge_prediction=str(greedy_fields["challenge_prediction"]),
            format_valid=int(greedy_fields["format_valid"]),
            confidence=float(raw_confidence),
            template_min_char_confidence="",
            template_mean_margin="",
        )
    )

    template_rows: list[dict[str, object]] = []
    for template_name, decoded in template_predictions.items():
        template_row = build_row(
            challenge_decoder=str(template_name),
            selected_template_decoder="",
            prediction=decoded.text,
            challenge_prediction=decoded.text,
            format_valid=int(is_valid_french_lp(decoded.text)),
            confidence=_mean(decoded.confidences),
            template_min_char_confidence=min(decoded.confidences) if decoded.confidences else 0.0,
            template_mean_margin=_mean(decoded.margins),
        )
        rows.append(template_row)
        template_rows.append(template_row)

    def append_selected(decoder_name: str, selected_template_row: dict[str, object]) -> None:
        selected = dict(selected_template_row)
        selected["challenge_decoder"] = decoder_name
        selected["selected_template_decoder"] = str(selected_template_row["challenge_decoder"])
        rows.append(selected)

    if template_rows:
        confidence_best = max(
            enumerate(template_rows),
            key=lambda item: (
                _float(item[1], "confidence"),
                _float(item[1], "template_min_char_confidence"),
                _float(item[1], "template_mean_margin"),
                -float(item[0]),
            ),
        )[1]
        append_selected("template_confidence_best", confidence_best)

        frequent = [row for row in template_rows if row["challenge_decoder"] in FREQUENT_TEMPLATE_DECODERS]
        rare = [row for row in template_rows if row["challenge_decoder"] in RARE_TEMPLATE_DECODERS]
        if frequent and rare:
            best_frequent = max(
                enumerate(frequent),
                key=lambda item: (
                    _float(item[1], "confidence"),
                    _float(item[1], "template_min_char_confidence"),
                    _float(item[1], "template_mean_margin"),
                    -float(item[0]),
                ),
            )[1]
            best_rare = max(
                enumerate(rare),
                key=lambda item: (
                    _float(item[1], "confidence"),
                    _float(item[1], "template_min_char_confidence"),
                    _float(item[1], "template_mean_margin"),
                    -float(item[0]),
                ),
            )[1]
            selected = best_rare if _float(best_rare, "confidence") - _float(best_frequent, "confidence") >= rare_template_min_conf_delta else best_frequent
        else:
            selected = confidence_best
        append_selected(DEFAULT_DECODER, selected)
    return rows


def _add_topk_votes(
    scores: list[dict[str, float]],
    denoms: list[dict[str, float]],
    *,
    item: SourceSlotProbs,
    top_k: int,
) -> None:
    probabilities = item.probabilities
    chars = list(str(item.alphabet))
    source_key = f"{item.source_id}__{item.model_id}"
    for slot in range(min(len(probabilities), len(scores))):
        ranked: list[tuple[str, float]] = []
        for index, probability in enumerate(list(probabilities[slot])):
            if index >= len(chars):
                continue
            char = normalize_lp_text(chars[index], allow_underscore=True)
            if len(char) != 1 or char not in XLPSR_CHALLENGE_CHARSET or char == "_":
                continue
            ranked.append((char, float(probability)))
        ranked.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
        for char, probability in ranked[:top_k]:
            if probability <= 0.0:
                continue
            scores[slot][char] = scores[slot].get(char, 0.0) + probability * float(item.weight)
            denoms[slot][source_key] = max(denoms[slot].get(source_key, 0.0), float(item.weight))


def _token_probs_from_sources(
    items: list[SourceSlotProbs],
    *,
    charset: list[str],
    max_slots: int,
    top_k: int,
) -> list[list[float]]:
    scores: list[dict[str, float]] = [defaultdict(float) for _ in range(max_slots)]
    denoms: list[dict[str, float]] = [defaultdict(float) for _ in range(max_slots)]
    for item in items:
        _add_topk_votes(scores, denoms, item=item, top_k=top_k)

    token_probs: list[list[float]] = []
    for slot, slot_scores in enumerate(scores):
        denom = sum(denoms[slot].values())
        token_probs.append([float(slot_scores.get(char, 0.0) / denom) if denom > 0 else 0.0 for char in charset])
    return token_probs


def row_from_slot_sources(
    *,
    scene: str,
    source_id: str,
    items: list[SourceSlotProbs],
    template_min_prob: float = 0.07,
    template_min_margin: float = 0.0,
    max_slots: int = 8,
    top_k: int = 3,
) -> dict[str, object]:
    charset = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_")
    token_probs = _token_probs_from_sources(items, charset=charset, max_slots=max_slots, top_k=top_k)
    raw_prediction, raw_confidences = _greedy_from_token_probs(token_probs, charset)
    template_predictions = {
        name: decode_french_lp_template_probs(
            token_probs,
            charset,
            FRENCH_LP_TEMPLATE_BY_NAME[name],
            min_prob=template_min_prob,
            min_margin=template_min_margin,
        )
        for name in FRENCH_LP_TEMPLATE_NAMES
    }
    rows = _challenge_prediction_rows(
        variant=source_id,
        scene=scene,
        predictor=source_id,
        raw_prediction=raw_prediction,
        raw_confidence=_mean(raw_confidences),
        raw_char_confidences=raw_confidences,
        template_predictions=template_predictions,
        confidence_threshold=0.0,
        default_target_length=max_slots,
        checkpoint_path=source_id,
    )
    return next(row for row in rows if row["challenge_decoder"] == DEFAULT_DECODER)
