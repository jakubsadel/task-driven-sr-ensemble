"""Dataset for ICIP-XLPSR challenge cropped LR sequences (dev *or* public).

The challenge organisers ship 4K full-frame burst sequences. Pre-cropped
folders under ``D:/Datasets/LicensePlates/extracted/`` hold, per sequence:

* ``lr-001.png`` … ``lr-NNN.png`` — pre-cropped LR plate frames at the
  native crop resolution (variable per sequence; see ``crop_meta.json``).
* ``crop_meta.json`` — bookkeeping (``num_frames``, ``crop_size_wh``).
* ``detections.json`` — frame-by-frame detection metadata.

The dev set has plate-text labels in ``ground_truth.csv``; the public
set does not. Both layouts are supported via the optional
``ground_truth_csv`` arg.

There is **no HR** in the cropped folders. Two emission modes:

* **Validation mode** (``for_training=False``, default) — emits
  ``lr_valid_masks=ones`` and ``hr_valid_mask=ones`` so
  :class:`AttachDefaultHrPos` can derive HR positions for bipartite
  upsampling. **No ``hr``** field. Suitable for OCR / SR-LR-consistency
  / photometric val losses; pixel-fidelity losses (L1/PSNR/SSIM) won't
  apply.

* **Training mode** (``for_training=True``) — same as above but also
  emits zero placeholders for ``hr``, ``char_target_hr``,
  ``char_mask_hr``, with ``hr_valid_mask=zeros``. Pixel and codebook
  losses then **self-gate to zero** on these samples (cLossCombiner
  multiplies by hr_valid_mask; CodebookCharSupervision gates on
  char-mass; PwcFlowSupervision gates on all-zero gt_lr_flow filled by
  the EnsureZeroGtFlow transform). Only OCR-on-SR loss fires —
  precisely the signal we want from a held-in dev split that has
  plate-text labels but no ground-truth HR.

Per-sample LR sizes vary across sequences. :class:`HomogeneousBatchSampler`
buckets by shape signature ``(H_hr, W_hr, K)`` so per-batch shapes stay
uniform.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from srforge.data import Entry
from srforge.dataset import Dataset
from srforge.registry import register_class

from task_driven_sr.inference.models.architectures.magnat.data.common import load_rgb_array, to_tensor_chw


_DEFAULT_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _read_ground_truth(csv_path: Path) -> dict[str, str]:
    """Parse a ground-truth CSV into a sequence-id -> plate text dict."""
    if not csv_path.exists():
        raise FileNotFoundError(f"ground_truth.csv not found at {csv_path}")
    out: dict[str, str] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(
                f"Unexpected CSV header in {csv_path}: {reader.fieldnames}"
            )
        sequence_field = "folder" if "folder" in reader.fieldnames else (
            "sequence_id" if "sequence_id" in reader.fieldnames else None
        )
        if sequence_field is None:
            raise ValueError(
                f"No folder / sequence_id column in {csv_path} (got {reader.fieldnames})"
            )
        plate_field = "license_plate" if "license_plate" in reader.fieldnames else (
            "label" if "label" in reader.fieldnames else None
        )
        if plate_field is None:
            raise ValueError(
                f"No license_plate / label column in {csv_path} (got {reader.fieldnames})"
            )
        for row in reader:
            out[row[sequence_field]] = row[plate_field]
    return out


def _read_all_sequences(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        raise FileNotFoundError(f"all_sequences.csv not found at {csv_path}")
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["sequence_id"]:
            raise ValueError(
                f"Unexpected all_sequences.csv header in {csv_path}: {reader.fieldnames}"
            )
        sequence_ids = [str(row["sequence_id"]).strip() for row in reader if str(row.get("sequence_id", "")).strip()]
    if not sequence_ids:
        raise ValueError(f"No sequence_id rows in {csv_path}")
    return sequence_ids


def _frame_sort_key(path: Path) -> tuple[int, str]:
    digits = "".join(char for char in path.stem if char.isdigit())
    if digits:
        return int(digits), path.name
    return 10**9, path.name


def _pad_to_max_shape(images: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not images:
        raise ValueError("Cannot pad an empty frame list")
    max_h = max(int(image.shape[0]) for image in images)
    max_w = max(int(image.shape[1]) for image in images)
    padded_images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for image in images:
        h, w = image.shape[:2]
        top = (max_h - h) // 2
        bottom = max_h - h - top
        left = (max_w - w) // 2
        right = max_w - w - left
        if top or bottom or left or right:
            padded = np.pad(
                image,
                ((top, bottom), (left, right), (0, 0)),
                mode="edge",
            )
        else:
            padded = image
        mask = np.zeros((max_h, max_w), dtype=np.float32)
        mask[top : top + h, left : left + w] = 1.0
        padded_images.append(np.ascontiguousarray(padded))
        masks.append(mask)
    return padded_images, masks


@register_class
class ChallengeDevCroppedDataset(Dataset):
    """Read pre-cropped challenge sequences (dev or public).

    Args:
        root: Path to the cropped folder
            (e.g. ``D:/Datasets/LicensePlates/extracted/challenge_dev_cropped``
            or ``.../challenge_public_cropped``).
        ground_truth_csv: Optional path to the source organiser's
            ``ground_truth.csv`` (must have columns ``folder, license_plate``).
            ``None`` for the public set, which has no GT — emitted Entry
            then has no ``label`` field.
        for_training: If True, emit zero placeholders for ``hr``,
            ``char_target_hr``, ``char_mask_hr`` and zero
            ``hr_valid_mask`` so HR-conditioned losses self-gate. Use
            this to mix the dev set into training. Default False
            (validation mode).
        scale: Upscaling factor — derives HR shapes as
            ``scale × LR``. Must match the model's ``scale`` (default 2).
        num_codebook_slots: Codebook size used to derive the shape of
            the zero ``char_target_hr`` placeholder in training mode.
            Must match the loss combiner's expected slot count.
        charset: Optional whitelist for label normalisation. Characters
            not in the set are dropped from the label string. Ignored
            when ``ground_truth_csv=None``.
        sequence_filter: Optional list of sequence names to subset (keep
            only these). Useful for smoke tests.
    """

    def __init__(
        self,
        root: Union[str, Path],
        ground_truth_csv: Optional[Union[str, Path]] = None,
        for_training: bool = False,
        scale: float = 2,
        target_hr_size: Optional[tuple[int, int]] = None,
        target_hr_size_exact: bool = False,
        min_scale: Optional[float] = None,
        num_codebook_slots: int = 39,
        null_codebook_slot: int = 36,
        epoch_length: Optional[int] = None,
        charset: str = _DEFAULT_CHARSET,
        sequence_filter: Optional[Sequence[str]] = None,
        frame_globs: Sequence[str] = ("lr-*.png",),
        use_all_sequences_csv: Optional[bool] = None,
        pad_to_max_frame_shape: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"cropped challenge root not found: {self.root}")
        # Per-sample adaptive scale option:
        #   ``target_hr_size = (H, W)`` activates per-sample scaling — each
        #   sequence's HR shape is computed so that the SR is at least
        #   ``target_hr_size`` while preserving the LR aspect ratio. The
        #   effective scale per sample is ``max(target_H / H_lr, target_W / W_lr)``,
        #   floored at ``min_scale`` if set. This lets us match an OCR's
        #   native input size and skip its internal bilinear resize.
        self.scale: float = float(scale)
        self.target_hr_size: Optional[tuple[int, int]] = (
            (int(target_hr_size[0]), int(target_hr_size[1]))
            if target_hr_size is not None else None
        )
        # When True, _hr_size_for_lr returns target_hr_size verbatim (allowing
        # non-uniform stretch and even downscaling for already-large LRs).
        # When False, target_hr_size is treated as a per-axis floor (legacy
        # aspect-preserving behaviour).
        self.target_hr_size_exact: bool = bool(target_hr_size_exact)
        self.min_scale: Optional[float] = (
            float(min_scale) if min_scale is not None else None
        )
        self.num_codebook_slots = int(num_codebook_slots)
        self.null_codebook_slot = int(null_codebook_slot)
        if not (0 <= self.null_codebook_slot < self.num_codebook_slots):
            raise ValueError(
                f"null_codebook_slot {self.null_codebook_slot} out of "
                f"range [0, {self.num_codebook_slots})"
            )
        self.frame_globs = tuple(str(pattern) for pattern in frame_globs) or ("lr-*.png",)
        self.pad_to_max_frame_shape = bool(pad_to_max_frame_shape)
        self.for_training = bool(for_training)
        # Oversampling for training mode: ``__len__`` reports
        # ``epoch_length`` (instead of len(seq_dirs)) so a small dev
        # split (~41 sequences) can take an equal-share slice of an
        # epoch when concatenated with much larger sources. Each access
        # wraps modulo the real sequence count, so identical seq_dir is
        # re-yielded — the deterministic in-place augmentation done in
        # the training preprocessing chain provides the per-epoch
        # variation. Leave ``None`` for validation (true count).
        self._epoch_length = int(epoch_length) if epoch_length else None
        self.charset = set(charset)

        sequence_csv = self.root / "all_sequences.csv"
        should_use_sequence_csv = sequence_csv.is_file() if use_all_sequences_csv is None else bool(use_all_sequences_csv)
        if should_use_sequence_csv:
            seqs = [self.root / sequence_id for sequence_id in _read_all_sequences(sequence_csv)]
            missing = [seq for seq in seqs if not seq.is_dir()]
            if missing:
                raise FileNotFoundError(f"Missing sequence folders listed in {sequence_csv}: {missing[:5]}")
        else:
            # Sort sequences lexically for determinism.
            seqs = sorted(p for p in self.root.iterdir() if p.is_dir() and p.name.startswith("seq_"))
        if sequence_filter is not None:
            allowed = set(sequence_filter)
            seqs = [s for s in seqs if s.name in allowed]
        if not seqs:
            raise ValueError(f"No seq_* directories under {self.root}")
        self._seq_dirs: list[Path] = seqs

        if ground_truth_csv is None:
            self._labels: Optional[list[str]] = None
        else:
            gt = _read_ground_truth(Path(ground_truth_csv))
            labels: list[str] = []
            for seq in self._seq_dirs:
                if seq.name not in gt:
                    raise KeyError(
                        f"No ground-truth entry for {seq.name} in {ground_truth_csv}"
                    )
                raw = gt[seq.name].upper()
                labels.append("".join(c for c in raw if c in self.charset))
            self._labels = labels

    def _frame_paths_for_sequence(self, seq_dir: Path) -> list[Path]:
        paths_by_name: dict[str, Path] = {}
        for pattern in self.frame_globs:
            for path in seq_dir.glob(pattern):
                if path.is_file():
                    paths_by_name.setdefault(path.name, path)
        return sorted(paths_by_name.values(), key=_frame_sort_key)

    def _load_sequence_images(self, seq_dir: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[Path]]:
        lr_paths = self._frame_paths_for_sequence(seq_dir)
        if not lr_paths:
            raise FileNotFoundError(
                f"No frames matching {self.frame_globs!r} in {seq_dir}"
            )

        lr_images = [load_rgb_array(p) for p in lr_paths]
        if self.pad_to_max_frame_shape:
            padded, masks = _pad_to_max_shape(lr_images)
            return padded, masks, lr_paths

        H_lr, W_lr = lr_images[0].shape[:2]
        for img, p in zip(lr_images, lr_paths):
            if img.shape[:2] != (H_lr, W_lr):
                raise ValueError(
                    f"Frame {p.name} shape {img.shape[:2]} differs from "
                    f"first frame {(H_lr, W_lr)} in {seq_dir.name}"
                )
        masks = [np.ones((H_lr, W_lr), dtype=np.float32) for _ in lr_images]
        return lr_images, masks, lr_paths

    # -------- per-sample shape lookup for HomogeneousBatchSampler -----
    #
    # NOTE: deliberately *not* exposed as ``shape_signature`` (the
    # default sampler auto-detect treats that name as a single canonical
    # signature for the whole dataset, collapsing 39 unique sigs into
    # one ill-formed key). Callers pass ``signature_fn=ds.signature_at``
    # when constructing :class:`HomogeneousBatchSampler` instead.

    def _hr_size_for_lr(self, H_lr: int, W_lr: int) -> tuple[int, int]:
        """Compute the per-sample HR shape (H_hr, W_hr) from a sample's LR shape.

        Three modes:
        * ``target_hr_size_exact=True``: returns ``target_hr_size`` verbatim
          (non-uniform stretch; allows downscaling for already-large LRs).
        * ``target_hr_size`` set without ``exact``: uniform per-axis floor —
          scale is the smallest value that puts SR at or above the target on
          both axes (preserves LR aspect).
        * Neither set: uniform ``scale`` from the constructor.
        """
        if self.target_hr_size is not None:
            if self.target_hr_size_exact:
                return self.target_hr_size
            target_h, target_w = self.target_hr_size
            scale_axis = max(target_h / max(H_lr, 1), target_w / max(W_lr, 1))
            if self.min_scale is not None:
                scale_axis = max(scale_axis, self.min_scale)
        else:
            scale_axis = self.scale
        return int(round(H_lr * scale_axis)), int(round(W_lr * scale_axis))

    def _build_signature_cache(self) -> None:
        # 5-tuple (H_lr, W_lr, H_hr, W_hr, K) so plates with different LR sizes
        # can never collide on the same signature even when per-sample scaling
        # rounds them to identical HR shapes.
        sigs: list[tuple[int, int, int, int, int]] = []
        for seq in self._seq_dirs:
            lr_files = self._frame_paths_for_sequence(seq)
            if not lr_files:
                raise ValueError(f"No frames matching {self.frame_globs!r} in {seq}")
            from PIL import Image
            sizes: list[tuple[int, int]] = []
            for path in lr_files if self.pad_to_max_frame_shape else lr_files[:1]:
                with Image.open(path) as im:
                    sizes.append(im.size)
            w = max(size[0] for size in sizes)
            h = max(size[1] for size in sizes)
            H_hr, W_hr = self._hr_size_for_lr(h, w)
            sigs.append((h, w, H_hr, W_hr, len(lr_files)))
        self._signature_cache = sigs

    def signature_at(self, idx: int) -> tuple[int, int, int]:
        """Per-sample ``(H_hr, W_hr, K)`` shape signature.

        Pass as ``signature_fn`` to :class:`HomogeneousBatchSampler`::

            sampler = HomogeneousBatchSampler(
                ds, batch_size=...,
                signature_fn=ds.signature_at,
            )
        """
        if not hasattr(self, "_signature_cache"):
            self._build_signature_cache()
        # Mirror __getitem__'s wrapping when epoch_length is in use.
        return self._signature_cache[int(idx) % len(self._seq_dirs)]

    # -------- core -----------------------------------------------------

    def __len__(self) -> int:
        if self._epoch_length is not None:
            return self._epoch_length
        return len(self._seq_dirs)

    def __getitem__(self, idx: int) -> Entry:
        # Wrap the virtual index into the real seq_dirs range when
        # epoch_length is in use (training mode oversampling).
        idx = int(idx) % len(self._seq_dirs)
        seq_dir = self._seq_dirs[idx]
        lr_images, lr_valid_masks_np, lr_paths = self._load_sequence_images(seq_dir)
        K = len(lr_images)
        H_lr, W_lr = lr_images[0].shape[:2]

        # (C, K, H_lr, W_lr) in [0, 255] — same convention as UFPR/synth datasets.
        lrs = torch.stack(
            [to_tensor_chw(img).clamp(0.0, 255.0).float() for img in lr_images],
            dim=1,
        )

        H_hr, W_hr = self._hr_size_for_lr(H_lr, W_lr)
        # ``hr_valid_mask`` stays at ones regardless of mode — it
        # encodes which HR pixels are *physically present* and is
        # consumed by :class:`AttachDefaultHrPos` to build the HR node
        # grid for bipartite upsampling. Zeroing it here would leave
        # the model with no HR queries → no SR. The separate
        # ``hr_loss_mask`` (added below in training mode only) handles
        # loss-supervision gating.
        hr_valid_mask = torch.ones((1, H_hr, W_hr), dtype=torch.float32)
        lr_valid_masks = torch.from_numpy(np.stack(lr_valid_masks_np, axis=0)).float()

        frame_ids = torch.arange(1, K + 1, dtype=torch.long)
        frame_names = [p.name for p in lr_paths]

        fields: dict = dict(
            name=seq_dir.name,
            lrs=lrs,
            lr_ref=lrs[:, 0].clone(),
            lr_ref_index=0,
            frame_ids=frame_ids,
            frame_names=frame_names,
            lr_paths=[str(p) for p in lr_paths],
            scene_relpath=seq_dir.name,
            hr_valid_mask=hr_valid_mask,
            lr_valid_masks=lr_valid_masks,
        )
        if self._labels is not None:
            fields["label"] = self._labels[idx]
        if self.for_training:
            # Zero placeholders for HR-side fields so the training
            # preprocessing pipeline (BuildCharSegmentationLabels,
            # MultiImageToGraphEntry) and HR-conditioned losses see a
            # well-formed Entry. ``hr_loss_mask=zeros`` gates HR-pixel
            # losses (cLossCombiner, CharWeightedL1, FFTHighFreqL1) to
            # zero per-sample so the SR isn't pushed toward this zero
            # placeholder image. CodebookCharSupervision self-gates on
            # all-null target. PwcFlowSupervision self-gates on all-
            # zero gt_lr_flow (filled by EnsureZeroGtFlow). Net effect:
            # only the OCR-on-SR loss provides training signal here.
            fields["hr"] = torch.zeros((3, H_hr, W_hr), dtype=torch.float32)
            fields["hr_loss_mask"] = torch.zeros((1, H_hr, W_hr), dtype=torch.float32)
            # No char_bboxes — emit a proper one-hot "all background"
            # target (channel ``null_codebook_slot`` = 1.0) so downstream
            # consumers that argmax the channel dim see the null class
            # everywhere, and the codebook-supervision loss self-gates
            # to zero on these samples (no char-mass anywhere).
            char_target_hr = torch.zeros(
                (self.num_codebook_slots, H_hr, W_hr), dtype=torch.float32,
            )
            char_target_hr[self.null_codebook_slot] = 1.0
            fields["char_target_hr"] = char_target_hr
            fields["char_mask_hr"] = torch.zeros((1, H_hr, W_hr), dtype=torch.float32)
        return Entry(**fields)
