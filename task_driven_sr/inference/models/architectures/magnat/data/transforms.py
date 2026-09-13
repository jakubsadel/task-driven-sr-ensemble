"""Inference-side graph transforms for the MagNAt SR pipeline.

Extracted from the training pipeline: only the two transforms needed
for SR inference on the cropped challenge sets.
"""

from __future__ import annotations

import torch

from srforge.data import GraphEntry
from srforge.registry import register_class
from srforge.transform import EntryTransform



@register_class
class BuildLrNodeMask(EntryTransform):
    """Flatten per-view LR valid masks into node-aligned ``lr_masks``.

    Reads ``lr_valid_masks`` of shape ``(K, H_LR, W_LR)`` (integer/bool, 1 =
    real plate pixel, 0 = padding) and writes ``lr_masks`` of shape
    ``(K*H*W, 1)`` bool in view-major, row-major (y, x) order — matching the
    layout ``MultiImageToGraphEntry`` uses for LR graph nodes.

    Feeds MagNAt's existing ``remove_masked=True`` path, which drops masked
    nodes from the LR graph before the radius graph is built.

    Args:
        mask_key: Field holding the per-view masks (default ``lr_valid_masks``).
        out_key: Output attribute name (default ``lr_masks``).
        remove_input: Drop the input mask field after flattening.
    """

    def __init__(
        self,
        *,
        mask_key: str = "lr_valid_masks",
        out_key: str = "lr_masks",
        remove_input: bool = True,
    ):
        super().__init__()
        self.mask_key = mask_key
        self.out_key = out_key
        self.remove_input = remove_input

    def transform_unbatched(self, entry: GraphEntry) -> GraphEntry:
        if self.mask_key not in entry:
            raise KeyError(
                f"'{self.mask_key}' not found in entry — did the dataset build per-view LR masks?"
            )
        mask = entry[self.mask_key]
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"Expected Tensor for {self.mask_key}, got {type(mask).__name__}")
        # MultiImageToGraphEntry may have promoted (K, H, W) → (1, K, H, W).
        while mask.ndim > 3:
            if mask.shape[0] == 1:
                mask = mask.squeeze(0)
            else:
                raise ValueError(
                    f"Unexpected lr_valid_masks shape {tuple(mask.shape)} — "
                    "expected (K, H, W) or (1, K, H, W)"
                )
        if mask.ndim != 3:
            raise ValueError(
                f"Expected (K, H, W) mask, got {tuple(mask.shape)}"
            )
        # Row-major flatten over (K, H, W) — matches the LR node order used by
        # MultiImageToGraphEntry's `_flatten_to_nodes((C, K, H, W))`.
        flat = mask.reshape(-1).bool().unsqueeze(-1)  # (K*H*W, 1)
        entry[self.out_key] = flat
        if self.remove_input:
            del entry[self.mask_key]
        return entry



@register_class
class AttachDefaultHrPos(EntryTransform):
    """Attach HR graph positions on a regular grid (no flow applied).

    Same output contract as :class:`AttachHrPosFromFlow` but the HR node
    positions are placed on a regular grid at the LR_ref frame (``fx = fy =
    0``). Used by the online SR→HR-refinement variant of MagNAt v3, where
    the offline LR_ref→HR flow is discarded and the model computes an
    SR→HR residual flow internally to refine these positions inside the
    forward pass.

    Reads HR spatial dims from ``entry.{hr_shape_source_key}`` — the field
    must be a tensor whose last two dims are ``(H_HR, W_HR)``. Defaults to
    ``"hr_valid_mask"`` because that is always present in the XLPSR
    preprocessing chain.

    Output attributes mirror ``AttachHrPosFromFlow``:
        hr_pos:         ``(N_valid, 2)`` — LR-coord positions of kept HR nodes
        hr_flat_idx:    ``(N_valid,)``   — flat ``y*W_HR + x`` per node
        hr_count:       scalar long tensor — node count for this sample
        hr_image_shape: ``(2,)`` long tensor ``(H_HR, W_HR)``

    Args:
        hr_shape_source_key: Entry field whose trailing two dims give
            ``(H_HR, W_HR)``.
        hr_valid_mask_key: Field holding the HR valid mask. If missing or
            ``None``, every HR pixel is kept.
        scale: Upscaling factor (default 2).
        hr_pos_key: Output attribute name for hr_pos.
    """

    def __init__(
        self,
        *,
        hr_shape_source_key: str = "hr_valid_mask",
        hr_valid_mask_key: str | None = "hr_valid_mask",
        scale: float = 2,
        lr_shape_source_key: str | None = None,
        hr_pos_key: str = "hr_pos",
        axis_scale_mode: str = "max",
    ):
        super().__init__()
        self.hr_shape_source_key = hr_shape_source_key
        self.hr_valid_mask_key = hr_valid_mask_key
        # Cast to float so non-integer scales (e.g. 2.78) survive division.
        # ``lr_shape_source_key`` (default None) — when set, the transform
        # computes scale per-sample from H_hr / H_lr instead of using the
        # constructor's ``scale``. Used by per-sample-adaptive datasets.
        # Default None to preserve legacy scale=2 behaviour exactly.
        self.scale = float(scale)
        self.lr_shape_source_key = lr_shape_source_key
        self.hr_pos_key = hr_pos_key
        # axis_scale_mode controls how scale is derived from H_hr/H_lr and
        # W_hr/W_lr when lr_shape_source_key is set:
        #   "max"      — single uniform scale = max(H_hr/H_lr, W_hr/W_lr)
        #                (legacy aspect-preserving behaviour)
        #   "per_axis" — independent scale_h and scale_w (allows non-uniform
        #                stretch when HR target shape doesn't match LR aspect)
        if axis_scale_mode not in ("max", "per_axis"):
            raise ValueError(
                f"axis_scale_mode must be 'max' or 'per_axis', got "
                f"'{axis_scale_mode}'"
            )
        self.axis_scale_mode = axis_scale_mode

    def transform_unbatched(self, entry: GraphEntry) -> GraphEntry:
        if self.hr_shape_source_key not in entry:
            raise KeyError(
                f"'{self.hr_shape_source_key}' not found in entry — "
                "AttachDefaultHrPos needs a tensor to read HR dims from."
            )
        source = entry[self.hr_shape_source_key]
        if not isinstance(source, torch.Tensor):
            raise TypeError(
                f"Expected Tensor for {self.hr_shape_source_key}, got "
                f"{type(source).__name__}"
            )
        if source.ndim < 2:
            raise ValueError(
                f"{self.hr_shape_source_key} must have at least 2 dims; got "
                f"{tuple(source.shape)}"
            )
        H_hr, W_hr = int(source.shape[-2]), int(source.shape[-1])

        # Resolve the LR↔HR coordinate scale. By default we use ``self.scale``
        # (uniform, baked in at config time). When ``lr_shape_source_key`` is
        # set we compute scale per-sample from the entry's LR shape — either
        # uniform (axis_scale_mode='max') or per-axis ('per_axis'), the latter
        # allowing non-uniform stretch when HR target doesn't match LR aspect.
        scale_h: float
        scale_w: float
        if self.lr_shape_source_key and self.lr_shape_source_key in entry:
            lr_src = entry[self.lr_shape_source_key]
            if hasattr(lr_src, "shape") and len(lr_src.shape) >= 2:
                H_lr = int(lr_src.shape[-2])
                W_lr = int(lr_src.shape[-1])
                if H_lr > 0 and W_lr > 0:
                    if self.axis_scale_mode == "per_axis":
                        scale_h = H_hr / H_lr
                        scale_w = W_hr / W_lr
                    else:
                        s = max(H_hr / H_lr, W_hr / W_lr)
                        scale_h = scale_w = s
                else:
                    scale_h = scale_w = float(self.scale)
            else:
                scale_h = scale_w = float(self.scale)
        else:
            scale_h = scale_w = float(self.scale)

        device = source.device
        dtype = torch.float32

        ys = torch.arange(H_hr, device=device, dtype=dtype)
        xs = torch.arange(W_hr, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        # Centred pixel-mapping convention: HR pixel ``i`` (centre at
        # ``i + 0.5`` in HR-continuous coords) lands at LR-pixel-index
        # coord ``(i + 0.5) / scale - 0.5``, which keeps the HR queries
        # centred over the LR cloud at every scale. The legacy
        # ``(i - 0.5) / scale`` form was numerically equivalent only at
        # ``scale=2``; for non-2 scales (any ``lr_scale_quanta`` value
        # other than 1.0) it introduced an asymmetric right/bottom
        # bias on the HR-pos grid that grew with ``(scale - 2)``.
        lr_y = (grid_y + 0.5) / scale_h - 0.5
        lr_x = (grid_x + 0.5) / scale_w - 0.5
        hr_pos_full = torch.stack([lr_y, lr_x], dim=-1).reshape(-1, 2)
        hr_flat_idx_full = torch.arange(H_hr * W_hr, device=device, dtype=torch.long)

        if self.hr_valid_mask_key and self.hr_valid_mask_key in entry:
            mask = entry[self.hr_valid_mask_key]
            while mask.ndim > 3:
                if mask.shape[0] == 1:
                    mask = mask.squeeze(0)
                else:
                    raise ValueError(
                        f"Unexpected hr_valid_mask shape {tuple(mask.shape)}"
                    )
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask.squeeze(0)
            if mask.shape != (H_hr, W_hr):
                raise ValueError(
                    f"hr_valid_mask shape {tuple(mask.shape)} does not match "
                    f"hr dims ({H_hr}, {W_hr})"
                )
            keep = mask.reshape(-1) > 0.5
            hr_pos = hr_pos_full[keep]
            hr_flat_idx = hr_flat_idx_full[keep]
        else:
            hr_pos = hr_pos_full
            hr_flat_idx = hr_flat_idx_full

        entry[self.hr_pos_key] = hr_pos
        entry["hr_flat_idx"] = hr_flat_idx
        entry["hr_count"] = torch.tensor([hr_pos.shape[0]], dtype=torch.long)
        entry["hr_image_shape"] = torch.tensor([H_hr, W_hr], dtype=torch.long)
        return entry
