"""Frozen sequence recognizers for the RAMS OCR-loss comparison."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from task_driven_sr.training.parseq import FrozenPARSeq


PPOCR_ID = "PaddlePaddle/PP-OCRv6_medium_rec_safetensors"
PPOCR_REVISION = "024cad6a831de75c2c3c26e711ba8c4a82ccd24b"
BRAZILIAN_SEPARATORS = ("-", " ", "·", ":")


def _validate_batch(sr: Tensor, labels: list[str], brazilian: list[bool]) -> None:
    if sr.ndim != 4 or sr.shape[1] != 3 or sr.shape[0] != len(labels) or len(labels) != len(brazilian):
        raise ValueError("Expected a BCHW RGB image, a label and a layout flag for each plate")
    if not labels or any(not (s.isascii() and s.isalnum()) for s in labels):
        raise ValueError("Expected nonempty, clean ASCII alphanumeric plate labels")


class PARSeqPilotLoss(nn.Module):
    """Per-plate causal teacher-forced character CE, including the terminal EOS."""

    def __init__(self, checkpoints: Path):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.teacher = FrozenPARSeq(str(Path(checkpoints) / "parseq/parseq-bb5792a6.pt"), decode_ar=True)
        self.eval()

    def _teacher_forced_logits(self, sr: Tensor, prefix: Tensor) -> Tensor:
        model = self.teacher.model
        images = F.interpolate(sr.float().clamp(0, 1), (32, 128), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        memory = model.encoder(images.mul(2).sub(1))
        length = prefix.shape[1]
        causal = torch.ones((length, length), dtype=torch.bool, device=sr.device).triu(1)
        tokenizer = self.teacher.tokenizer
        padding = (prefix == tokenizer.pad_id) | (prefix == tokenizer.eos_id)
        hidden = model.decode(prefix, memory, tgt_mask=causal, query_mask=causal, padding_mask=padding)
        return model.head(hidden)

    def forward(self, sr: Tensor, labels: list[str], brazilian: list[bool]) -> Tensor:
        _validate_batch(sr, labels, brazilian)
        if max(map(len, labels)) > self.teacher.model.max_label_length:
            raise ValueError("Plate exceeds PARSeq's maximum label length")
        tokenizer = self.teacher.tokenizer
        tokens = tokenizer.encode(labels, torch.device("cpu")).to(sr.device)
        logits = self._teacher_forced_logits(sr, tokens[:, :-1])
        targets = tokens[:, 1:]
        ce = F.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=tokenizer.pad_id, reduction="none")
        return (ce.sum(1) / targets.ne(tokenizer.pad_id).sum(1)).mean()


def _plate_ctc(logits: Tensor, labels: list[str], brazilian: list[bool], char_ids: dict[str, int]) -> Tensor:
    """Marginalize the accepted spellings, with exact full-vocabulary probabilities."""
    _, steps, _ = logits.shape
    candidates, rows, columns = [], [], []
    for row, (label, allow_separator) in enumerate(zip(labels, brazilian, strict=True)):
        spellings = [label]
        if allow_separator and len(label) > 3:
            spellings.extend(label[:3] + sep + label[3:] for sep in BRAZILIAN_SEPARATORS)
        for col, spelling in enumerate(spellings):
            required = len(spelling) + sum(a == b for a, b in zip(spelling, spelling[1:]))
            if required <= steps:
                candidates.append([char_ids[c] for c in spelling])
                rows.append(row)
                columns.append(col)
        if not rows or rows[-1] != row:
            raise ValueError(f"No feasible CTC alignment for {label!r} in {steps} timesteps")

    # CTC paths can use only blank and target characters. Run the alternatives
    # on this small alphabet, then restore its full-vocabulary mass at every step.
    # This avoids replicating 18,710 scores per timestep for each spelling.
    alphabet = sorted({0}.union(*candidates))
    compact_ids = {token: i for i, token in enumerate(alphabet)}
    compact = logits.index_select(-1, torch.tensor(alphabet, device=logits.device))
    log_mass = compact.logsumexp(-1) - logits.logsumexp(-1)
    row_ids = torch.tensor(rows, device=logits.device)
    conditional = compact.log_softmax(-1).index_select(0, row_ids)
    targets = [compact_ids[token] for candidate in candidates for token in candidate]
    conditional_nll = F.ctc_loss(
        conditional.transpose(0, 1), torch.tensor(targets, device=logits.device),
        [steps] * len(candidates), [len(c) for c in candidates], blank=0, reduction="none",
    )
    log_probs = logits.new_full((len(labels), len(BRAZILIAN_SEPARATORS) + 1), -torch.inf)
    log_probs[row_ids, torch.tensor(columns, device=logits.device)] = -conditional_nll
    nll = -log_probs.logsumexp(1) - log_mass.sum(1)
    return (nll / logits.new_tensor([len(label) for label in labels])).mean()


class PPOCRPilotLoss(nn.Module):
    """PP-OCRv6 Medium CTC with a layout-dependent optional separator."""

    def __init__(self, checkpoints: Path):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForTextRecognition

        # The pilot's shared checkpoint root serves PARSeq. PP-OCR uses the
        # standard Hugging Face cache, addressed by the immutable model revision.
        self.processor = AutoImageProcessor.from_pretrained(PPOCR_ID, revision=PPOCR_REVISION)
        with torch.random.fork_rng(devices=[]):
            self.teacher = AutoModelForTextRecognition.from_pretrained(PPOCR_ID, revision=PPOCR_REVISION)
        self.char_ids = {ch: idx for idx, ch in enumerate(self.processor.character_list)}
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def preprocess(self, sr: Tensor) -> Tensor:
        # One dense batch has exactly one native input geometry. Use the same
        # resize, BGR order, normalization and right padding as the pinned processor.
        size = self.processor.get_target_size([sr.shape[-2:]])
        image = F.interpolate(sr.float().clamp(0, 1), (size.height, size.width), mode="bilinear", align_corners=False)
        bgr = image.flip(1).sub(0.5).div(0.5)
        return F.pad(bgr, (0, max(0, self.processor.pad_size["width"] - size.width)))

    def forward(self, sr: Tensor, labels: list[str], brazilian: list[bool]) -> Tensor:
        _validate_batch(sr, labels, brazilian)
        features = self.teacher.model(self.preprocess(sr)).last_hidden_state
        sequence = self.teacher.head.encoder(features).last_hidden_state
        # The public prediction head applies softmax. Its linear layer supplies
        # the original logits needed for numerically stable log probabilities.
        logits = self.teacher.head.head(sequence)
        return _plate_ctc(logits.float(), labels, brazilian, self.char_ids)
