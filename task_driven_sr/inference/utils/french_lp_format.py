from __future__ import annotations

from dataclasses import dataclass
import re
from itertools import zip_longest
from typing import Mapping, Sequence


FRENCH_NEW_RE = re.compile(r"^[A-Z]{2}[0-9]{3}[A-Z]{2}$")
FRENCH_OLD_RE = re.compile(
    r"^(?:"
    r"[0-9]{3}[A-Z]{3}[0-9]{2}|"
    r"[0-9]{4}[A-Z]{2}[0-9]{2}|"
    r"[0-9]{2}[A-Z]{3}[0-9]{3}|"
    r"[0-9]{3}[A-Z]{2}[0-9]{3}"
    r")$"
)
XLPSR_CHALLENGE_CHARSET = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_")
DIGIT_CHARS = frozenset("0123456789")
LETTER_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(frozen=True)
class FrenchLPTemplate:
    name: str
    pattern: str
    example: str

    @property
    def target_length(self) -> int:
        return len(self.pattern)


@dataclass(frozen=True)
class TemplateDecodedPrediction:
    text: str
    confidences: tuple[float, ...]
    margins: tuple[float, ...]


FRENCH_LP_TEMPLATES = (
    FrenchLPTemplate(name="LLDDDLL", pattern="LLDDDLL", example="WD272DE"),
    FrenchLPTemplate(name="DDDDLLDD", pattern="DDDDLLDD", example="9712RE15"),
    FrenchLPTemplate(name="DDDLLLDD", pattern="DDDLLLDD", example="986TRQ70"),
    FrenchLPTemplate(name="DDLLLDDD", pattern="DDLLLDDD", example="58FJE975"),
    FrenchLPTemplate(name="DDDLLDDD", pattern="DDDLLDDD", example="753AY974"),
)
FRENCH_LP_TEMPLATE_NAMES = tuple(template.name for template in FRENCH_LP_TEMPLATES)
FRENCH_LP_TEMPLATE_ALIASES: Mapping[str, str] = {
    "new": "LLDDDLL",
    "old_3d_3l": "DDDLLLDD",
    "old_4d_2l": "DDDDLLDD",
}
_FRENCH_LP_TEMPLATE_BY_CANONICAL_NAME = {template.name: template for template in FRENCH_LP_TEMPLATES}
FRENCH_LP_TEMPLATE_BY_NAME: Mapping[str, FrenchLPTemplate] = dict(_FRENCH_LP_TEMPLATE_BY_CANONICAL_NAME)
for alias, canonical_name in FRENCH_LP_TEMPLATE_ALIASES.items():
    FRENCH_LP_TEMPLATE_BY_NAME[alias] = _FRENCH_LP_TEMPLATE_BY_CANONICAL_NAME[canonical_name]


def _resolve_template(template: str | FrenchLPTemplate) -> FrenchLPTemplate:
    if isinstance(template, FrenchLPTemplate):
        return template

    try:
        return FRENCH_LP_TEMPLATE_BY_NAME[str(template)]
    except KeyError as exc:
        valid = ", ".join(sorted(FRENCH_LP_TEMPLATE_BY_NAME))
        raise ValueError(f"Unknown French LP template {template!r}; expected one of {valid}") from exc


def _candidate_indexes(token_chars: Sequence[str], expected_kind: str) -> list[int]:
    if expected_kind == "D":
        allowed = DIGIT_CHARS
    elif expected_kind == "L":
        allowed = LETTER_CHARS
    else:
        raise ValueError(f"Unsupported French LP template kind {expected_kind!r}")

    indexes = [
        index
        for index, token in enumerate(token_chars)
        if len(str(token)) == 1 and str(token).upper() in allowed
    ]
    if not indexes:
        raise ValueError(f"No candidate tokens available for template kind {expected_kind!r}")
    return indexes


def decode_french_lp_template_probs(
    token_probs: Sequence[Sequence[float]],
    token_chars: Sequence[str],
    template: str | FrenchLPTemplate,
    *,
    min_prob: float = 0.0,
    min_margin: float = 0.0,
) -> TemplateDecodedPrediction:
    resolved = _resolve_template(template)
    min_prob = float(min_prob)
    min_margin = float(min_margin)
    text: list[str] = []
    confidences: list[float] = []
    margins: list[float] = []
    candidates_by_kind = {
        "D": _candidate_indexes(token_chars, "D"),
        "L": _candidate_indexes(token_chars, "L"),
    }

    for position, expected_kind in enumerate(resolved.pattern):
        if position >= len(token_probs):
            text.append("_")
            confidences.append(0.0)
            margins.append(0.0)
            continue

        row = token_probs[position]
        probs_by_char: dict[str, float] = {}
        for index in candidates_by_kind[expected_kind]:
            if index >= len(row):
                continue
            char = str(token_chars[index]).upper()
            probs_by_char[char] = probs_by_char.get(char, 0.0) + float(row[index])

        scored = sorted(
            ((prob, char) for char, prob in probs_by_char.items()),
            key=lambda item: item[0],
            reverse=True,
        )
        if not scored:
            text.append("_")
            confidences.append(0.0)
            margins.append(0.0)
            continue

        best_prob, best_char = scored[0]
        second_prob = scored[1][0] if len(scored) > 1 else 0.0
        margin = round(best_prob - second_prob, 12)
        confidences.append(best_prob)
        margins.append(margin)
        text.append("_" if best_prob < min_prob or margin < min_margin else best_char)

    return TemplateDecodedPrediction(
        text="".join(text),
        confidences=tuple(confidences),
        margins=tuple(margins),
    )


def normalize_lp_text(text: str, *, allow_underscore: bool = False) -> str:
    """Uppercase text and keep only challenge plate characters."""
    allowed = XLPSR_CHALLENGE_CHARSET if allow_underscore else (XLPSR_CHALLENGE_CHARSET - {"_"})
    return "".join(char for char in str(text).strip().upper() if char in allowed)


def _matches_template_with_missing(text: str, template: FrenchLPTemplate) -> bool:
    if len(text) != template.target_length:
        return False

    for char, expected_kind in zip(text, template.pattern):
        if char == "_":
            continue
        if expected_kind == "D" and char not in DIGIT_CHARS:
            return False
        if expected_kind == "L" and char not in LETTER_CHARS:
            return False
    return True


def is_valid_french_lp(text: str) -> bool:
    normalized = normalize_lp_text(text, allow_underscore=True)
    return any(_matches_template_with_missing(normalized, template) for template in FRENCH_LP_TEMPLATES)


def enforce_challenge_length(text: str, *, target_length: int) -> str:
    if target_length < 1:
        raise ValueError(f"target_length must be positive, got {target_length}")

    normalized = normalize_lp_text(text, allow_underscore=True)
    if len(normalized) >= target_length:
        return normalized[:target_length]
    return normalized + ("_" * (target_length - len(normalized)))


def apply_confidence_abstention(
    text: str,
    confidences: Sequence[float],
    *,
    threshold: float,
    target_length: int,
) -> str:
    normalized = enforce_challenge_length(text, target_length=target_length)
    output: list[str] = []
    for index, char in enumerate(normalized):
        confidence = float(confidences[index]) if index < len(confidences) else 0.0
        output.append("_" if confidence < threshold else char)
    return "".join(output)


def challenge_score_proxy(gt: str, pred: str) -> int:
    normalized_gt = normalize_lp_text(gt, allow_underscore=False)
    normalized_pred = normalize_lp_text(pred, allow_underscore=True)
    score = 0

    for gt_char, pred_char in zip_longest(normalized_gt, normalized_pred, fillvalue=""):
        if pred_char in {"", "_"}:
            continue
        if gt_char and pred_char == gt_char:
            score += 2
        else:
            score -= 1

    return score


def wrong_non_empty_chars(gt: str, pred: str) -> int:
    normalized_gt = normalize_lp_text(gt, allow_underscore=False)
    normalized_pred = normalize_lp_text(pred, allow_underscore=True)
    wrong = 0

    for gt_char, pred_char in zip_longest(normalized_gt, normalized_pred, fillvalue=""):
        if pred_char in {"", "_"}:
            continue
        if not gt_char or pred_char != gt_char:
            wrong += 1

    return wrong
