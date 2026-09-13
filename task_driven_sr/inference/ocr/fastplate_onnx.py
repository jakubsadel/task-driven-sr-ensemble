from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from task_driven_sr.inference.data.image_utils import fit_image_to_canvas


CONFIG_KEYS = {
    "max_plate_slots",
    "alphabet",
    "pad_char",
    "img_height",
    "img_width",
    "keep_aspect_ratio",
    "interpolation",
    "image_color_mode",
}
REQUIRED_CONFIG_KEYS = {
    "max_plate_slots",
    "alphabet",
    "pad_char",
    "img_height",
    "img_width",
}
VALID_CHARS = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_")
EXPECTED_FASTPLATE_MODELS = (
    (
        "cct-s-v1-global-model",
        "cct_s_v1_global.onnx",
        "cct_s_v1_global_plate_config.yaml",
    ),
    (
        "cct-s-v2-global-model",
        "cct_s_v2_global.onnx",
        "cct_s_v2_global_plate_config.yaml",
    ),
    (
        "cct-xs-v2-global-model",
        "cct_xs_v2_global.onnx",
        "cct_xs_v2_global_plate_config.yaml",
    ),
    (
        "european-plates-mobile-vit-v2-model",
        "european_mobile_vit_v2_ocr.onnx",
        "european_mobile_vit_v2_ocr_config.yaml",
    ),
)


def resolve_onnx_providers(provider_mode: str) -> list[str] | None:
    normalized = str(provider_mode).strip().lower()
    if normalized == "auto":
        return None
    if normalized == "cpu":
        return ["CPUExecutionProvider"]
    if normalized == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    raise ValueError(f"Unsupported ONNX provider mode {provider_mode!r}; expected cpu, cuda, or auto")


@dataclass(frozen=True)
class PlateConfig:
    max_plate_slots: int
    alphabet: str
    pad_char: str
    img_height: int
    img_width: int
    keep_aspect_ratio: bool = False
    interpolation: str = "linear"
    image_color_mode: str = "rgb"


def _parse_scalar(value: str) -> str | bool | int:
    stripped = value.strip()
    if "#" in stripped:
        stripped = stripped.split("#", 1)[0].strip()
    if stripped.startswith("["):
        return stripped
    if len(stripped) >= 2 and stripped[0] in {"'", '"'} and stripped[-1] == stripped[0]:
        stripped = stripped[1:-1]
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if re.fullmatch(r"-?\d+", stripped):
        return int(stripped)
    return stripped


def parse_plate_config_text(text: str) -> PlateConfig:
    values: dict[str, str | bool | int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        if key not in CONFIG_KEYS:
            continue
        values[key] = _parse_scalar(raw_value)

    missing = sorted(REQUIRED_CONFIG_KEYS - set(values))
    if missing:
        raise ValueError(f"Missing fast-plate config keys: {missing}")
    return PlateConfig(
        max_plate_slots=int(values["max_plate_slots"]),
        alphabet=str(values["alphabet"]),
        pad_char=str(values["pad_char"]),
        img_height=int(values["img_height"]),
        img_width=int(values["img_width"]),
        keep_aspect_ratio=bool(values.get("keep_aspect_ratio", False)),
        interpolation=str(values.get("interpolation", "linear")),
        image_color_mode=str(values.get("image_color_mode", "rgb")),
    )


def load_plate_config(path: Path) -> PlateConfig:
    return parse_plate_config_text(path.read_text(encoding="utf-8"))


def _softmax_if_needed(output: np.ndarray) -> np.ndarray:
    values = output.astype(np.float32)
    if values.size == 0:
        return values
    if float(values.min()) >= 0.0 and float(values.max()) <= 1.0:
        sums = values.sum(axis=-1)
        if np.all((sums > 0.98) & (sums < 1.02)):
            return values
    values = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(values)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def preprocess_for_fastplate(image: Image.Image, config: PlateConfig) -> np.ndarray:
    resized = fit_image_to_canvas(
        image,
        target_size=(config.img_width, config.img_height),
        keep_aspect_ratio=bool(config.keep_aspect_ratio),
    )
    if config.image_color_mode == "rgb":
        return np.asarray(resized.convert("RGB"), dtype=np.uint8)
    if config.image_color_mode == "grayscale":
        gray = np.asarray(resized.convert("L"), dtype=np.uint8)
        return gray[..., None]
    raise ValueError(f"Unsupported image_color_mode={config.image_color_mode!r}")


def decode_plate(probabilities: np.ndarray, alphabet: str, pad_char: str = "_") -> tuple[str, list[float]]:
    indices = probabilities.argmax(axis=-1)
    chars = [alphabet[int(index)] for index in indices]
    confidences = [float(probabilities[slot, int(index)]) for slot, index in enumerate(indices)]
    plate = "".join(chars).rstrip(pad_char)
    return plate, confidences[: len(plate)]


def _target_length_from_candidates(candidates: list[tuple[np.ndarray, str, float]]) -> int:
    scores = {7: 0.0, 8: 0.0}
    for probabilities, alphabet, weight in candidates:
        plate, confidences = decode_plate(probabilities, alphabet)
        if len(plate) in scores:
            scores[len(plate)] += float(weight) * (sum(confidences) / max(len(confidences), 1))
    if scores[8] > scores[7]:
        return 8
    return 7


def fuse_ocr_candidates(
    candidates: list[tuple[np.ndarray, str, float]],
    *,
    target_length: int | None = None,
    min_confidence: float = 0.25,
) -> str:
    if not candidates:
        return "_______"
    if target_length is None:
        target_length = _target_length_from_candidates(candidates)
    if target_length not in (7, 8):
        raise ValueError(f"target_length must be 7 or 8, got {target_length}")

    fused: list[str] = []
    for slot in range(target_length):
        scores = {char: 0.0 for char in VALID_CHARS if char != "_"}
        total_weight = 0.0
        for probabilities, alphabet, weight in candidates:
            if slot >= probabilities.shape[0]:
                continue
            for index, char in enumerate(alphabet):
                normalized = char.upper()
                if normalized not in scores:
                    continue
                scores[normalized] += float(weight) * float(probabilities[slot, index])
            total_weight += float(weight)
        if total_weight <= 0:
            fused.append("_")
            continue
        char, score = max(scores.items(), key=lambda item: (item[1], item[0]))
        confidence = score / total_weight
        fused.append(char if confidence >= min_confidence else "_")
    return "".join(fused)


class FastPlateONNXPredictor:
    def __init__(self, model_path: Path, config_path: Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.config = load_plate_config(self.config_path)
        available = ort.get_available_providers()
        if providers is None:
            providers = ["CPUExecutionProvider"]
        providers = [provider for provider in providers if provider in available]
        if not providers:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        input_shape = list(self.session.get_inputs()[0].shape)
        if input_shape and input_shape[-1] == 1 and self.config.image_color_mode != "grayscale":
            self.config = replace(self.config, image_color_mode="grayscale")
        self.output_name = "plate"
        output_names = [output.name for output in self.session.get_outputs()]
        if self.output_name not in output_names:
            self.output_name = output_names[0]

    def predict_probabilities(self, images: list[Image.Image]) -> list[np.ndarray]:
        if not images:
            return []
        batch = np.stack([preprocess_for_fastplate(image, self.config) for image in images], axis=0).astype(np.uint8)
        raw_output = self.session.run([self.output_name], {"input": batch})[0]
        probabilities = raw_output.reshape((-1, self.config.max_plate_slots, len(self.config.alphabet))).astype(np.float32)
        return [probabilities[index] for index in range(probabilities.shape[0])]


class FastPlateEnsemble:
    def __init__(self, models_dir: Path, min_confidence: float = 0.25, providers: list[str] | None = None) -> None:
        self.models_dir = Path(models_dir)
        self.min_confidence = float(min_confidence)
        self.predictors: list[FastPlateONNXPredictor] = []
        self.missing_model_ids: list[str] = []
        for model_id, model_name, config_name in EXPECTED_FASTPLATE_MODELS:
            model_dir = self.models_dir / model_id
            model_path = model_dir / model_name
            config_path = model_dir / config_name
            if not model_path.is_file() or not config_path.is_file():
                self.missing_model_ids.append(model_id)
                continue
            self.predictors.append(FastPlateONNXPredictor(model_path, config_path, providers=providers))

    @property
    def available(self) -> bool:
        return len(self.predictors) == len(EXPECTED_FASTPLATE_MODELS) and not self.missing_model_ids

    def predict_text(self, images: list[Image.Image]) -> str:
        candidates: list[tuple[np.ndarray, str, float]] = []
        for predictor in self.predictors:
            for probabilities in predictor.predict_probabilities(images):
                candidates.append((probabilities, predictor.config.alphabet, 1.0))
        return fuse_ocr_candidates(candidates, min_confidence=self.min_confidence)

    def predict_source_slot_probs(self, source_images: dict[str, Image.Image]):
        from task_driven_sr.inference.utils.xlpsr_fusion import SourceSlotProbs

        output = []
        if not source_images:
            return output
        source_ids = list(source_images)
        images = [source_images[source_id] for source_id in source_ids]
        for predictor in self.predictors:
            model_id = predictor.model_path.parent.name
            for source_id, probabilities in zip(source_ids, predictor.predict_probabilities(images), strict=True):
                output.append(
                    SourceSlotProbs(
                        source_id=source_id,
                        model_id=model_id,
                        probabilities=probabilities,
                        alphabet=predictor.config.alphabet,
                        weight=1.0,
                    )
                )
        return output
